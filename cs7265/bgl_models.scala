// CS 7265 term project — Step 4: models on the BGL sliding-window features (tests the conjecture)
// Run inside WSL (from ~/cs7265):
//   spark-shell --master yarn --driver-memory 4g -i bgl_models.scala < /dev/null > run_bgl_models.log 2>&1; tr '\r' '\n' < run_bgl_models.log | grep -aE "split:|valid:|class weights|^[A-D]\\. |^  [A-Z]|paper"
// Five seeds:  for s in 1 2 3 4 5; do SEED=$s spark-shell --master yarn --driver-memory 4g -i bgl_models.scala < /dev/null > run_bgl_models_s$s.log 2>&1; done
// Input (in HDFS): /user/mehmet/bgl_features  (from bgl_features.scala)
// Paper (BGL, 6 h windows sliding 1 h): linear SVM F = 0.85, decision tree F = 0.74
//
// Rows printed:
//   A. baselines at the default threshold (LR, DT, linear SVM)              -> reproduction check against [1]
//   B. RF and GBT with class weights, raw counts and IDF                    -> ensemble + IDF effect
//   C. threshold tuned on a validation slice (last 20% of the training period) -> the conjecture rows
//   D. undersampling the normal class 1:1, 1:5, 1:10 (RF + IDF)             -> resampling vs class weights

import org.apache.spark.sql.functions._
import org.apache.spark.sql.DataFrame
import org.apache.spark.ml.feature.IDF
import org.apache.spark.ml.linalg.Vector
import org.apache.spark.ml.classification._
import org.apache.spark.ml.evaluation.BinaryClassificationEvaluator

val SEED = sys.env.getOrElse("SEED", "42").toLong
val IN = "hdfs://localhost:9000/user/mehmet/bgl_features"
val base = spark.read.parquet(IN).withColumn("t", col("ts").cast("long")).cache()

// ---- time-ordered 80/20 split, as in the paper; IDF fitted on the training period only
val cut = base.stat.approxQuantile("t", Array(0.8), 0.0)(0)
val idf = new IDF().setInputCol("features").setOutputCol("featuresIdf").fit(base.filter($"t" <= cut))
val df = idf.transform(base).cache()
val train = df.filter($"t" <= cut).cache(); val test = df.filter($"t" > cut).cache()
val vcut = train.stat.approxQuantile("t", Array(0.8), 0.0)(0)
val core = train.filter($"t" <= vcut).cache(); val valid = train.filter($"t" > vcut).cache()

def npos(d: DataFrame) = d.filter($"label" === 1.0).count()
println(f"split: train ${train.count()}%,d (anomalous ${npos(train)}%,d)  test ${test.count()}%,d (anomalous ${npos(test)}%,d)  seed $SEED")
println(f"valid: core ${core.count()}%,d (anomalous ${npos(core)}%,d)  validation ${valid.count()}%,d (anomalous ${npos(valid)}%,d)")

def withW(d: DataFrame): DataFrame = {
  val p = npos(d).toDouble / d.count()
  d.withColumn("w", when($"label" === 1.0, 0.5 / p).otherwise(0.5 / (1 - p)))
}
val trainW = withW(train); val coreW = withW(core)
println(f"class weights (train): positive ${0.5 / (npos(train).toDouble / train.count())}%.2f")

// ---- scoring helpers
val second = udf((v: Vector) => v(1))
def scored(pred: DataFrame): DataFrame =
  pred.withColumn("score", if (pred.columns.contains("probability")) second($"probability") else second($"rawPrediction"))
val prAuc = new BinaryClassificationEvaluator().setMetricName("areaUnderPR")
def prf(rows: Array[(Double, Double)], pick: Double => Boolean): (Double, Double, Double) = {
  val tp = rows.count { case (s, l) => l == 1.0 && pick(s) }.toDouble
  val fp = rows.count { case (s, l) => l == 0.0 && pick(s) }.toDouble
  val fn = rows.count { case (s, l) => l == 1.0 && !pick(s) }.toDouble
  val p = if (tp + fp == 0) 0.0 else tp / (tp + fp); val r = if (tp + fn == 0) 0.0 else tp / (tp + fn)
  (p, r, if (p + r == 0) 0.0 else 2 * p * r / (p + r))
}
def collectSL(d: DataFrame) = d.select("score", "label").collect().map(r => (r.getDouble(0), r.getDouble(1)))
def timed[T](b: => T): (T, Double) = { val t = System.nanoTime; val r = b; (r, (System.nanoTime - t) / 1e9) }

// default threshold: use the model's own prediction column
def report(name: String, pred: DataFrame, secs: Double): Unit = {
  val rows = pred.select("prediction", "label").collect().map(r => (r.getDouble(0), r.getDouble(1)))
  val (p, r, f) = prf(rows, _ == 1.0)
  println(f"  $name%-40s P $p%.3f  R $r%.3f  F $f%.3f  PR-AUC ${prAuc.evaluate(pred)}%.3f  train $secs%.0f s")
}
// tuned threshold: fit on core, pick the threshold that maximizes F on validation, apply it to test
def tuned(name: String, fit: DataFrame => DataFrame => DataFrame): Unit = {
  val (model, secs) = timed(fit(coreW))
  val v = collectSL(scored(model(valid)))
  val cands = (v.map(_._1).distinct.sorted :+ Double.NegativeInfinity)
  val (thr, fv) = if (v.exists(_._2 == 1.0)) cands.map(t => (t, prf(v, _ > t)._3)).maxBy(_._2) else (Double.NaN, 0.0)
  val testPred = scored(model(test))
  val (p, r, f) = if (thr.isNaN) prf(collectSL(testPred).map { case (s, l) => (s, l) }, _ > 0.5) else prf(collectSL(testPred), _ > thr)
  println(f"  $name%-40s P $p%.3f  R $r%.3f  F $f%.3f  PR-AUC ${prAuc.evaluate(testPred)}%.3f  thr ${thr}%.4f (valid F $fv%.3f)  train $secs%.0f s")
}

val lr  = (fc: String) => new LogisticRegression().setMaxIter(100).setRegParam(0.01).setFeaturesCol(fc)
val dt  = (fc: String) => new DecisionTreeClassifier().setMaxDepth(10).setMaxBins(64).setSeed(SEED).setFeaturesCol(fc)
val svm = (fc: String) => new LinearSVC().setMaxIter(100).setRegParam(0.01).setFeaturesCol(fc)
val rf  = (fc: String) => new RandomForestClassifier().setNumTrees(200).setMaxDepth(12).setSeed(SEED).setFeaturesCol(fc).setWeightCol("w")
val gbt = (fc: String) => new GBTClassifier().setMaxIter(100).setMaxDepth(5).setStepSize(0.1).setSeed(SEED).setFeaturesCol(fc).setWeightCol("w")

println("A. baselines, default threshold, raw counts (compare with paper)")
val (mLr, sLr)   = timed(lr("features").fit(train));      report("Logistic regression", mLr.transform(test), sLr)
val (mDt, sDt)   = timed(dt("features").fit(train));      report("Decision tree", mDt.transform(test), sDt)
val (mSvm, sSvm) = timed(svm("features").fit(train));     report("Linear SVM", mSvm.transform(test), sSvm)

println("B. ensembles with class weights, default threshold")
val (mRf, sRf)   = timed(rf("features").fit(trainW));     report("Random forest + weights", mRf.transform(test), sRf)
val (mGb, sGb)   = timed(gbt("features").fit(trainW));    report("GBT + weights", mGb.transform(test), sGb)
val (mRfI, sRfI) = timed(rf("featuresIdf").fit(trainW));  report("Random forest + weights + IDF", mRfI.transform(test), sRfI)
val (mGbI, sGbI) = timed(gbt("featuresIdf").fit(trainW)); report("GBT + weights + IDF", mGbI.transform(test), sGbI)

println("C. threshold tuned on validation (fit on first 80% of the training period)")
tuned("Linear SVM + tuned threshold",                 d => { val m = svm("features").fit(d); x => m.transform(x) })
tuned("Random forest + weights + IDF + tuned thr",    d => { val m = rf("featuresIdf").fit(d); x => m.transform(x) })
tuned("GBT + weights + IDF + tuned thr",              d => { val m = gbt("featuresIdf").fit(d); x => m.transform(x) })

println("D. undersampling the normal class instead of class weights (RF + IDF, default threshold)")
for (ratio <- Seq(1, 5, 10)) {
  val pos = train.filter($"label" === 1.0); val neg = train.filter($"label" === 0.0)
  val frac = math.min(1.0, ratio * pos.count().toDouble / neg.count())
  val us = pos.union(neg.sample(false, frac, SEED)).withColumn("w", lit(1.0))
  val (m, s) = timed(rf("featuresIdf").fit(us))
  report(s"Random forest + IDF, undersample 1:$ratio", m.transform(test), s)
}

println("paper (BGL, sliding 6 h / 1 h): linear SVM F = 0.85, decision tree F = 0.74")
System.exit(0)
