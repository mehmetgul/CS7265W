import org.apache.spark.sql.functions._
import org.apache.spark.ml.classification.{LogisticRegression, DecisionTreeClassifier, LinearSVC, RandomForestClassifier}
import org.apache.spark.ml.evaluation.BinaryClassificationEvaluator
import org.apache.spark.sql.DataFrame

val IN = "hdfs://localhost:9000/user/mehmet/hdfs_features"
val df = spark.read.parquet(IN).withColumn("t", col("ts").cast("long")).cache()
val n = df.count()

// time-ordered 80/20 split, as in the paper
val cut = df.stat.approxQuantile("t", Array(0.8), 0.0001)(0)
val train = df.filter($"t" <= cut).cache(); val test = df.filter($"t" > cut).cache()
def rate(d: DataFrame) = d.filter($"label" === 1.0).count().toDouble / d.count()
println(f"split: train ${train.count()}%,d (pos ${100*rate(train)}%.2f%%)  test ${test.count()}%,d (pos ${100*rate(test)}%.2f%%)")

// class weights: inverse frequency on the training set
val pos = rate(train); val wPos = 0.5 / pos; val wNeg = 0.5 / (1 - pos)
val trainW = train.withColumn("w", when($"label" === 1.0, wPos).otherwise(wNeg))
println(f"class weights: positive $wPos%.2f  negative $wNeg%.3f")

val prAuc = new BinaryClassificationEvaluator().setMetricName("areaUnderPR")
def report(name: String, pred: DataFrame, secs: Double): Unit = {
  val tp = pred.filter($"label" === 1.0 && $"prediction" === 1.0).count().toDouble
  val fp = pred.filter($"label" === 0.0 && $"prediction" === 1.0).count().toDouble
  val fn = pred.filter($"label" === 1.0 && $"prediction" === 0.0).count().toDouble
  val p = if (tp + fp == 0) 0.0 else tp / (tp + fp); val r = if (tp + fn == 0) 0.0 else tp / (tp + fn)
  val f = if (p + r == 0) 0.0 else 2 * p * r / (p + r)
  val auc = if (pred.columns.contains("rawPrediction")) prAuc.evaluate(pred) else Double.NaN
  println(f"$name%-28s P $p%.4f  R $r%.4f  F $f%.4f  PR-AUC $auc%.4f  train ${secs}%.0f s")
}
def timed[T](b: => T): (T, Double) = { val t = System.nanoTime; val r = b; (r, (System.nanoTime - t) / 1e9) }

val (lr,  tLr)  = timed(new LogisticRegression().setMaxIter(100).setRegParam(0.01).fit(train))
report("LR", lr.transform(test), tLr)
val (lrW, tLrW) = timed(new LogisticRegression().setMaxIter(100).setRegParam(0.01).setWeightCol("w").fit(trainW))
report("LR + class weights", lrW.transform(test), tLrW)
val (dt,  tDt)  = timed(new DecisionTreeClassifier().setMaxDepth(10).setMaxBins(64).fit(train))
report("Decision tree", dt.transform(test), tDt)
val (svm, tSvm) = timed(new LinearSVC().setMaxIter(100).setRegParam(0.01).fit(train))
report("Linear SVM", svm.transform(test), tSvm)
val (svmW, tSvmW) = timed(new LinearSVC().setMaxIter(100).setRegParam(0.01).setWeightCol("w").fit(trainW))
report("Linear SVM + class weights", svmW.transform(test), tSvmW)
val (rf,  tRf)  = timed(new RandomForestClassifier().setNumTrees(100).setMaxDepth(10).setWeightCol("w").fit(trainW))
report("Random forest + weights", rf.transform(test), tRf)
println("paper (HDFS): LR F=0.98  DT F=0.98  SVM F=0.98")
