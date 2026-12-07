# CS 7265 Term Project — Log Anomaly Detection on Spark

Team: Mehmet Gul (mgul2), Coy Korak (rkorak) · Fall 2026 · Kennesaw State University

Reference paper: He et al., "Experience Report: System Log Analysis for Anomaly Detection," ISSRE 2016.
Data: Loghub HDFS_v1 and BGL (https://github.com/logpai/loghub).

Everything runs inside WSL2 Ubuntu on a single-node Hadoop 3.5.0 / Spark 4.2.0 cluster.
Never run these in PowerShell; the prompt must read `mehmet@DESKTOP-K53SQJC:~$` (or your own
Linux prompt). Replace `mehmet` with your own username in paths if you set up your own machine.

---

## Every session

```bash
wsl -d Ubuntu-24.04          # from PowerShell; prompt changes to the Linux one
~/cluster-start.sh           # starts ssh, HDFS, YARN; prints jps
jps                          # must list NameNode, DataNode, SecondaryNameNode, ResourceManager, NodeManager
hdfs dfsadmin -safemode get  # must say OFF before any write (takes ~30 s after startup)
cd ~/cs7265
```

Stop at the end of the day, in this order:
```bash
stop-yarn.sh
stop-dfs.sh
```

---

## One-time setup (done 2026-10-30)

### 1. Download HDFS_v1 (178 MB zip → 1.5 GB log)
```bash
mkdir -p ~/data && cd ~/data
sudo apt install -y unzip
wget https://zenodo.org/records/8196385/files/HDFS_v1.zip
unzip HDFS_v1.zip
ls -la ~/data ~/data/preprocessed
```
Expected: `HDFS.log` (1,577,982,906 bytes) in `~/data`, `anomaly_label.csv` in `~/data/preprocessed/`.

### 2. Load into HDFS
```bash
hdfs dfs -mkdir -p /user/mehmet/hdfs
hdfs dfs -put ~/data/HDFS.log ~/data/preprocessed/anomaly_label.csv /user/mehmet/hdfs/
hdfs dfs -ls -h /user/mehmet/hdfs/
```
Expected: `HDFS.log 1.5 G` and `anomaly_label.csv 17.8 M`.
If `mkdir` says "Name node is in safe mode", wait 30 s and retry.

### 3. Project folder
```bash
mkdir -p ~/cs7265
cp /mnt/c/Users/Mehmet/PROJECTS/school-project/*.scala ~/cs7265/
cd ~/cs7265
```
Keep code under `~/cs7265`, not `/mnt/c/...`; the Windows mount is slow.

---

## Pipeline

### Step 1 — HDFS features (`hdfs_features.scala`)
Parses every log line, masks block IDs / IPs / numbers to form event templates,
assigns event IDs by frequency, groups by block ID, builds one count vector per
block, joins the anomaly labels, and writes Parquet.

```bash
spark-shell --master yarn --driver-memory 4g -i hdfs_features.scala
```
Output: `hdfs://localhost:9000/user/mehmet/hdfs_features` (columns: blockId, label, ts, features).

Numbers to record from the console (they go in the report):

| Printed line | Paper's value | Ours (2026-10-30) |
| --- | --- | --- |
| lines / parsed / unparsed | 11,175,629 | 11,175,629 / 11,175,629 / 0 |
| event templates | 29 | 54 |
| blocks / anomalous / % | 575,061 / 16,838 / 2.93% | 575,061 / 16,838 / 2.93% (exact match) |
| elapsed, cores | — | 95 s, 2 cores |

Method note: templates come from regex masking (block IDs -> `<BLK>`, IPs -> `<IP>`, paths -> `<PATH>`,
any digit-bearing token -> `<*>`), not Drain. The first version masked only pure numbers and produced
34,388 templates because `subdir32`-style tokens stayed distinct; fixed the same night. 54 vs 29 is
exception-message granularity (e.g. seven `writeBlock ... received exception ...` variants that Drain
merges). Sanity check: template E7 `allocateBlock` occurs exactly 575,061 times, once per block.
Reported in the final report, Section 3.1.

Type `:quit` to leave the Scala shell.

### Step 2 — Baselines (`hdfs_baselines.scala`)
LR, decision tree, linear SVM on the Parquet features; time-ordered 80/20 split (80th percentile of
each block's first timestamp); inverse-frequency class weights; precision, recall, F, PR-AUC on the
test split; plus a first random forest with weights. Training time per model is printed.

```bash
spark-shell --master yarn --driver-memory 4g -i hdfs_baselines.scala
```
Target: F ≈ 0.98 on HDFS for LR, DT and SVM, within 0.02 of the paper.

Results 2026-10-30 (split: train 460,012 blocks, 3.29% positive; test 115,049, 1.46% positive;
class weights positive 15.18 / negative 0.517):

| Model | P | R | F | PR-AUC | train s | Paper F |
| --- | --- | --- | --- | --- | --- | --- |
| LR | 1.0000 | 0.9590 | 0.9791 | 0.9985 | 8 | 0.98 |
| LR + class weights | 0.7751 | 1.0000 | 0.8733 | 0.9840 | 4 | — |
| Decision tree | 1.0000 | 0.9964 | **0.9982** | 0.9985 | 3 | 0.98 |
| Linear SVM | 1.0000 | 0.9423 | 0.9703 | 0.9930 | 55 | 0.98 |
| Linear SVM + class weights | 0.7751 | 1.0000 | 0.8733 | 0.9266 | 48 | — |
| Random forest (100 trees, depth 10) + weights | 0.9987 | 0.9441 | 0.9707 | **0.9995** | 23 | — |

Findings: all three baselines reproduce the paper within 0.02 F. Class weights hurt on HDFS
(precision drops to 0.78 at recall 1.00) — the data is separable enough that the default threshold
is already right; weighted LR and weighted SVM produce the identical confusion matrix, i.e. a fixed
set of ~488 normal blocks that look anomalous to any linear model. The random forest has the best
ranking (PR-AUC 0.9995) but a mis-set threshold; threshold tuning on a validation slice is the fix.
Test-period positive rate (1.46%) is 2.25x lower than training (3.29%): report it.
`netlib-blas ... libblas.so.3` warning is harmless (Java fallback); `sudo apt install -y libopenblas0` removes it.

### Step 3 — BGL features (`bgl_features.scala`)
One-time data load (done 2026-12-05):
```bash
cd ~/data
wget https://zenodo.org/records/8196385/files/BGL.zip     # 57.5 MB
unzip -o BGL.zip                                           # BGL.log, 743,185,031 bytes
hdfs dfs -mkdir -p /user/mehmet/bgl
hdfs dfs -put -f ~/data/BGL.log /user/mehmet/bgl/          # shows as 708.8 M
```
Parses each line (field 0 = alert tag, `-` means normal; field 1 = unix time; then component, level,
content), masks content into templates (component + level + content with hex and digit-bearing tokens
masked), counts (hour, event) pairs, then sums six consecutive hours per window: 6 h windows sliding 1 h,
as in the paper. A window is anomalous if any message in it is failure-labelled. Only complete windows kept.

```bash
spark-shell --master yarn --driver-memory 4g -i bgl_features.scala < /dev/null > run_bgl_features.log 2>&1
tr '\r' '\n' < run_bgl_features.log | grep -aE "lines:|event templates|hours with|windows:|wrote"
```
Output: `hdfs://localhost:9000/user/mehmet/bgl_features` (windowId, label, ts, features).

| Printed line | Paper | Ours (2026-12-05) |
| --- | --- | --- |
| lines / unparsed | 4,747,963 | 4,747,963 / 0 |
| failure-labelled lines | 348,460 (7.34%) | 348,460 (7.34%) (exact match) |
| event templates | 385 | 778 (finer regex masking) |
| hours with messages / span | — | 3,607 / 214.7 days |
| windows / anomalous | — | 4,938 / 2,439 (49.39%) |
| elapsed | — | 18 s on 2 cores |

Note: BGL is imbalanced per message (7.34%) but not per window (49.4%): one failure line marks a 6 h window.

### Step 4 — BGL models (`bgl_models.scala`)
Time-ordered 80/20 split; IDF fitted on the training period; for tuned rows the model is fitted on the
first 80% of the training period and the F-maximizing threshold is chosen on the last 20% (validation).

```bash
spark-shell --master yarn --driver-memory 4g -i bgl_models.scala < /dev/null > run_bgl_models.log 2>&1
tr '\r' '\n' < run_bgl_models.log | grep -aE "split:|valid:|class weights|^[A-D]\. |^  [A-Z]|paper"
```
Results 2026-12-05 (train 3,951 windows, 51.0% anomalous; test 987, 43.1%; validation 790; class weight 0.98):

| Model | P | R | F | PR-AUC |
| --- | --- | --- | --- | --- |
| Paper: linear SVM | | | 0.85 | |
| Paper: decision tree | | | 0.74 | |
| Logistic regression | 0.940 | 0.624 | 0.750 | 0.877 |
| Decision tree | 0.970 | 0.605 | 0.745 | 0.767 |
| Linear SVM | 0.993 | 0.325 | 0.489 | 0.787 |
| RF + weights (same with IDF) | 0.988 | 0.598 | 0.745 | 0.940 |
| GBT + weights (same with IDF) | 1.000 | 0.675 | 0.806 | 0.928 |
| Linear SVM, tuned threshold | 0.843 | 0.706 | 0.768 | 0.853 |
| RF + weights + IDF, tuned threshold | 0.887 | 0.758 | 0.817 | 0.904 |
| **GBT + weights + IDF, tuned threshold** | 0.962 | 0.767 | **0.853** | 0.923 |
| RF + IDF, undersample 1:1 / 1:5 / 1:10 | 0.981 | 0.605 | 0.748 | 0.929 |

Findings: tuned GBT matches the paper's best (0.853 vs 0.85) and beats its tree (0.74), via recall.
IDF changes nothing for trees (per-feature scaling cannot change tree splits). Weights (0.98) and
undersampling change nothing because BGL windows are nearly balanced. Our linear SVM does not reproduce 0.85.
GBT and DT are deterministic with these settings (all rows, all features); RF depends on the seed (`SEED=n`).

### Step 5 — Scaling (`hdfs_features_timed.scala`)
Same as step 1 plus `System.exit(0)` at the end so it can run in a loop. Run on YARN, not `local[N]`
(local mode hung on the last task of a stage on 2026-12-01; YARN never did).

YARN's defaults fit only 3 executors, so `$HADOOP_HOME/etc/hadoop/yarn-site.xml` was given (backup in
`~/yarn-site.xml.bak`):
```xml
<property><name>yarn.nodemanager.resource.memory-mb</name><value>53248</value></property>
<property><name>yarn.nodemanager.resource.cpu-vcores</name><value>24</value></property>
<property><name>yarn.scheduler.maximum-allocation-mb</name><value>16384</value></property>
<property><name>yarn.scheduler.maximum-allocation-vcores</name><value>8</value></property>
```
then `stop-yarn.sh && start-yarn.sh`.

Sweep (N executors of 1 core / 1 GB; waits until all executors are up before the job starts):
```bash
for n in 1 2 4 6 8 10 12 14 16 20 24; do for rep in 1 2; do
  spark-shell --master yarn --driver-memory 4g --num-executors $n --executor-cores 1 --executor-memory 1g \
    --conf spark.scheduler.minRegisteredResourcesRatio=1.0 --conf spark.scheduler.maxRegisteredResourcesWaitingTime=120s \
    -i hdfs_features_timed.scala < /dev/null > sweep_${n}_${rep}.log 2>&1
  s=$(tr '\r' '\n' < sweep_${n}_${rep}.log | grep -a 'elapsed' | sed -E 's/.*elapsed ([0-9]+) s.*/\1/')
  echo "$n,$rep,${s:-FAILED}" | tee -a scaling_sweep.csv
done; done
```
`cores` in the printed line never shows less than 2 on YARN (defaultParallelism minimum); trust `--num-executors`.

Two-run sweep 2026-12-05 (`scaling_sweep.csv`, mean of two runs; runs differ by at most 3 s):

| Executors | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 20 | 24 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Seconds | 151.5 | 80.5 | 45.0 | 30.5 | 30.5 | 32.0 | 30.0 | 30.0 | 31.0 | 34.0 | 35.5 |

Five times faster on 6 executors than on 1, flat from 6 to 16, slower past 16. The plateau starts before
the 12 tasks of the parsing stage (HDFS.log = 12 HDFS blocks), so past 6 executors the shared disk,
DataNode and memory bus are the limit, not cores.

---

## Useful commands

| Task | Command |
| --- | --- |
| HDFS health | `hdfs dfsadmin -report` |
| List project data | `hdfs dfs -ls -h /user/mehmet/` |
| Delete an output before re-running | `hdfs dfs -rm -r /user/mehmet/hdfs_features` |
| Spark UI while a job runs | http://localhost:4040 |
| YARN UI | http://localhost:8088 |
| Job logs after it finishes | `yarn logs -applicationId <id>` |
| Inspect Parquet quickly | `spark-shell` then `spark.read.parquet("hdfs://localhost:9000/user/mehmet/hdfs_features").show(5)` |

## Troubleshooting
- `The token '&&' is not a valid statement separator` — you are in PowerShell. Run `wsl -d Ubuntu-24.04` first.
- `Name node is in safe mode` — wait 30 s after `cluster-start.sh`, check with `hdfs dfsadmin -safemode get`.
- `Command 'unzip' not found` — `sudo apt install -y unzip`.
- Daemon missing from `jps` — `tail -50 /opt/hadoop/logs/hadoop-$USER-<daemon>-$(hostname).log`.
- Everything slow — data or code is under `/mnt/c`. Move it to `~`.
- `cp: cannot stat '/mnt/c/...'` — the file was saved to a different Windows folder (usually Downloads). Move it, or paste the file contents with `cat > file <<'EOF' ... EOF` directly in WSL.
- A bash command typed at `scala>` fails — type `:quit` first. Three prompts: `PS C:\>` PowerShell, `user@machine:~$` bash, `scala>` Scala.
- A run looks stuck — check progress with `tr '\r' '\n' < run.log | grep -a Stage | tail -2` twice, a minute apart. Results print to the log as they finish; the grep after the command only runs when Spark exits.
- `spark-shell --master local[N]` hangs on the last task of a stage — use `--master yarn` instead.
- `grep elapsed` output looks huge — progress bars share the line; pipe through `tr '\r' '\n'` first.

## Run log
| Date | Step | Result |
| --- | --- | --- |
| 2026-10-30 | Download + load HDFS_v1 | 1.5 G log + 17.8 M labels in HDFS |
| 2026-10-30 | Step 1, v1 | 34,388 templates (masking bug), block counts correct |
| 2026-10-30 | Step 1, v2 | 54 templates; 575,061 / 16,838 / 2.93%; 95 s on 2 cores; Parquet written |
| 2026-10-30 | Step 2 | Baselines reproduced (LR 0.979, DT 0.998, SVM 0.970); RF PR-AUC 0.9995 |
| 2026-12-01 | Step 5 in local mode | hung on the last task (both 1 and 2 cores); abandoned |
| 2026-12-05 | Step 1 on YARN | 94 s on 2 cores; counts unchanged |
| 2026-12-05 | YARN limits raised | 8 GB -> 52 GB, 24 vcores |
| 2026-12-05 | Step 3 BGL features | 4,747,963 lines; 348,460 failure lines; 778 templates; 4,938 windows (49.39% anomalous) |
| 2026-12-05 | Step 4 BGL models | tuned GBT F 0.853 (paper SVM 0.85, DT 0.74); IDF / weights / undersampling no effect |
| 2026-12-05 | Step 5 scaling | two-run sweep 1-24 executors: 151.5 s (1) -> 30.5 s (6) -> flat to 16 -> 35.5 s (24) |
