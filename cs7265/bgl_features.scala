// CS 7265 term project — Step 3: BGL log -> 6-hour sliding-window event-count features (window slides 1 h), as in He et al. [1]
// Run inside WSL (from ~/cs7265):
//   spark-shell --master yarn --driver-memory 4g -i bgl_features.scala < /dev/null > run_bgl_features.log 2>&1; tr '\r' '\n' < run_bgl_features.log | grep -aE "lines:|event templates|  E[0-9]|hours with|windows:|wrote"
// Input  (in HDFS): /user/mehmet/bgl/BGL.log
// Output (in HDFS): /user/mehmet/bgl_features  (Parquet: windowId, label, ts, features)
// Paper Table I (BGL): 4,747,963 messages, 348,460 failure-labelled (7.34%), 385 event types

import org.apache.spark.sql.functions._
import org.apache.spark.ml.linalg.Vectors

val t0 = System.nanoTime
val IN  = "hdfs://localhost:9000/user/mehmet/bgl/BGL.log"
val OUT = "hdfs://localhost:9000/user/mehmet/bgl_features"
val WIN_H  = 6        // window length in hours
val STEP_S = 3600L    // window slides by 1 hour

// ---- 1. parse. Example line:
// - 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected
// field 0 = alert tag ("-" = normal, anything else = failure), 1 = unix seconds, 7 = component, 8 = level, 9 = content
val raw = sc.textFile(IN)
val parsed = raw.flatMap { line =>
  val f = line.split(" ", 10)
  if (f.length >= 9 && f(1).nonEmpty && f(1).forall(_.isDigit))
    Some((f(1).toLong, f(0) != "-", f(7), f(8), if (f.length == 10) f(9) else ""))
  else None
}.cache()
val nRaw = raw.count(); val nParsed = parsed.count(); val nAnomLines = parsed.filter(_._2).count()
println(f"lines: $nRaw%,d  parsed: $nParsed%,d  unparsed: ${nRaw - nParsed}%,d  failure-labelled: $nAnomLines%,d (${100.0 * nAnomLines / nParsed}%.2f%%)   [paper: 4,747,963 / 348,460 = 7.34%%]")

// ---- 2. template = component + level + content with variable parts masked (same masking idea as HDFS)
val hexRe = """0x[0-9a-fA-F]+""".r
val numRe = """\S*\d\S*""".r            // any token containing a digit (node IDs, addresses, counters) -> <*>
def template(comp: String, lvl: String, c: String): String =
  comp + " " + lvl + ": " + numRe.replaceAllIn(hexRe.replaceAllIn(c, "<HEX>"), "<*>")

// event IDs by frequency (E1 = most common). reduceByKey + collect instead of countByValue.
val tplCounts = parsed.map { case (_, _, comp, lvl, c) => (template(comp, lvl, c), 1L) }.reduceByKey(_ + _).collect().sortBy(-_._2)
val tplIndex = tplCounts.map(_._1).zipWithIndex.toMap
val nTpl = tplIndex.size
println(s"event templates: $nTpl   [paper: 385]")
tplCounts.take(25).zipWithIndex.foreach { case ((tpl, cnt), i) => println(f"  E${i + 1}%-3d ${cnt}%,12d  ${tpl.take(110)}") }
val bIdx = sc.broadcast(tplIndex)

// ---- 3. hourly counts first (4.7 M lines -> a few thousand hours), then sum 6 consecutive hours per window
val tMin = parsed.map(_._1).min(); val tMax = parsed.map(_._1).max()
val lastStart = ((tMax - tMin) / STEP_S).toInt - (WIN_H - 1)       // keep only complete windows
// (closures below copy every value they need into block-local vals: spark-shell otherwise ships stale REPL fields)
val hourly = { val t0m = tMin; val st = STEP_S; val bi = bIdx
  parsed.map { case (t, a, comp, lvl, c) => (((t - t0m) / st).toInt, bi.value(template(comp, lvl, c)), a) } }.cache()
val hourCounts = hourly.map { case (h, e, _) => ((h, e), 1.0) }.reduceByKey(_ + _)
val hourAnom   = hourly.map { case (h, _, a) => (h, a) }.reduceByKey(_ || _)
println(f"hours with messages: ${hourAnom.count()}%,d   span: ${(tMax - tMin) / 86400.0}%.1f days")

// an event in hour h belongs to the windows starting at h-5 .. h
val windowsOf: Int => Seq[Int] = { val ls = lastStart; val wh = WIN_H; (h: Int) => (0 until wh).map(h - _).filter(k => k >= 0 && k <= ls) }
val winVec = { val wo = windowsOf; val nt = nTpl
  hourCounts.flatMap { case ((h, e), c) => wo(h).map(k => ((k, e), c)) }
    .reduceByKey(_ + _)
    .map { case ((k, e), c) => (k, (e, c)) }
    .groupByKey()
    .map { case (k, it) => val s = it.toSeq.sortBy(_._1); (k, Vectors.sparse(nt, s.map(_._1).toArray, s.map(_._2).toArray)) } }
val winLab = { val wo = windowsOf; hourAnom.flatMap { case (h, a) => wo(h).map(k => (k, a)) }.reduceByKey(_ || _) }

val rows = { val t0m = tMin; val st = STEP_S
  winVec.join(winLab).map { case (k, (v, a)) => (k, if (a) 1.0 else 0.0, t0m + k * st, v) } }
val df = spark.createDataFrame(rows).toDF("windowId", "label", "ts", "features").cache()

val nWin = df.count(); val nPosW = df.filter($"label" === 1.0).count()
println(f"windows: $nWin%,d  anomalous: $nPosW%,d  (${100.0 * nPosW / nWin}%.2f%%)   window ${WIN_H} h, step 1 h")

df.write.mode("overwrite").parquet(OUT)
println(f"wrote $OUT   elapsed ${(System.nanoTime - t0) / 1e9}%.0f s   cores ${sc.defaultParallelism}")
System.exit(0)
