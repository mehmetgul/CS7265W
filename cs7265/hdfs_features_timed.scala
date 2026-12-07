// CS 7265 term project — Step 1: HDFS log -> per-block event-count features
// Run inside WSL:  spark-shell --master yarn --driver-memory 4g -i hdfs_features.scala
// Inputs (in HDFS):  /user/mehmet/hdfs/HDFS.log   /user/mehmet/hdfs/anomaly_label.csv
// Output (in HDFS):  /user/mehmet/hdfs_features  (Parquet: blockId, label, ts, features)

import org.apache.spark.sql.functions._
import org.apache.spark.ml.linalg.{Vectors, SparseVector}
import org.apache.spark.sql.Row

val t0 = System.nanoTime
val IN  = "hdfs://localhost:9000/user/mehmet/hdfs/HDFS.log"
val LBL = "hdfs://localhost:9000/user/mehmet/hdfs/anomaly_label.csv"
val OUT = "hdfs://localhost:9000/user/mehmet/hdfs_features"

// ---- 1. parse header: "081109 203615 148 INFO dfs.DataNode$PacketResponder: <content>"
val headerRe = """^(\d{6}) (\d{6}) (\d+) (\w+) (\S+): (.*)$""".r
val raw = sc.textFile(IN)
val parsed = raw.flatMap {
  case headerRe(date, time, pid, level, comp, content) => Some((date + time, level, comp, content))
  case _ => None
}.cache()
val nRaw = raw.count(); val nParsed = parsed.count()
println(f"lines: $nRaw%,d  parsed: $nParsed%,d  unparsed: ${nRaw - nParsed}%,d")

// ---- 2. template = content with variable parts masked (stand-in for Drain on the full log)
val blkRe = """blk_-?\d+""".r
val ipRe  = """/?\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d+)?""".r
val pathRe = """(?<=\s)/\S+""".r
val numRe  = """\S*\d\S*""".r
def template(c: String): String = numRe.replaceAllIn(pathRe.replaceAllIn(ipRe.replaceAllIn(blkRe.replaceAllIn(c, "<BLK>"), "<IP>"), "<PATH>"), "<*>")

// (template, blockId, ts)  — a line that names several blocks counts for each of them, as in loglizer
val events = parsed.flatMap { case (ts, _, comp, content) =>
  val tpl = comp + ": " + template(content)
  blkRe.findAllIn(content).toSeq.distinct.map(b => (tpl, b, ts))
}.cache()

// ---- 3. event IDs by template frequency (E1 = most common)
val tplIndex = events.map(_._1).countByValue().toSeq.sortBy(-_._2).zipWithIndex
  .map { case ((tpl, cnt), i) => (tpl, (i, cnt)) }.toMap
val nTpl = tplIndex.size
println(s"event templates: $nTpl")
tplIndex.toSeq.sortBy(_._2._1).take(40).foreach { case (tpl, (i, cnt)) => println(f"  E${i + 1}%-3d ${cnt}%,12d  $tpl") }
val bIdx = sc.broadcast(tplIndex.map { case (k, (i, _)) => (k, i) })

// ---- 4. per-block count vector + first timestamp
val perBlock = events.map { case (tpl, b, ts) => (b, (bIdx.value(tpl), ts)) }
  .groupByKey()
  .map { case (b, it) =>
    val counts = it.groupBy(_._1).map { case (e, xs) => (e, xs.size.toDouble) }.toSeq.sortBy(_._1)
    val ts = it.map(_._2).min
    (b, ts, Vectors.sparse(nTpl, counts.map(_._1).toArray, counts.map(_._2).toArray))
  }
val feat = spark.createDataFrame(perBlock).toDF("blockId", "ts", "features")

// ---- 5. labels
val labels = spark.read.option("header", "true").csv(LBL)
  .select(col("BlockId").as("blockId"), when(col("Label") === "Anomaly", 1.0).otherwise(0.0).as("label"))
val df = feat.join(labels, "blockId").select("blockId", "label", "ts", "features").cache()

val nBlk = df.count(); val nPos = df.filter($"label" === 1.0).count()
println(f"blocks: $nBlk%,d  anomalous: $nPos%,d  (${100.0 * nPos / nBlk}%.2f%%)   [paper: 575,061 / 16,838 = 2.93%%]")

df.write.mode("overwrite").parquet(OUT)
println(f"wrote $OUT   elapsed ${(System.nanoTime - t0) / 1e9}%.0f s   cores ${sc.defaultParallelism}")
System.exit(0)
