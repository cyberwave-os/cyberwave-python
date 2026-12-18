# Time-series datasets: pack, bind, play

Tools around time-series datasets
(https://docs.cyberwave.com/feature-reference/datasets/timeseries): pack a recorded
dataset for upload and publish its channels' rows to the twins bound to them, as sensor
readings from a script.

A sensor binding (`twin.metadata.data_sources[slot]`) says which dataset column is
which sensor; the recorded data is viewed on the twins in **Replay** mode. In **Live**
and **Simulation** a sensor takes whatever is published to it, from the device, from
your own script (`twin.publish`, see "Publishing values: sensors and channels" in the SDK
README) or from `player.py`, which publishes a dataset's rows for every bound slot of
the chosen twins, in the mode you pick with `--affect`.

| Tool | What it does |
|---|---|
| `make_zip.py` | Packs a data folder plus a recipe into an upload zip: recipe at the root as `cyberwave-timeseries.json`, the folder stored under its own name, Parquet files stored without recompression. |
| `player.py` | Publishes a dataset's rows: reads the twins' bindings, fetches rows window by window and sends `cyberwave/twin/{uuid}/metrics` messages at `speed ×` real time, as Live readings or, with `--affect simulation`, as the simulation's. `--from-folder` plays a local Parquet folder without the API. |
| `local_reader.py` | Helper for `--from-folder`: long-layout Parquet + recipe reader. |
| `recipes/example.json` | Example recipe for a long-layout Parquet export: machine telemetry of a packaging line, with a `slots` template. |
| `bindings/example.json` | Bindings file for three example twins (used by the offline dry run). |

Install from this folder: `pip install -r requirements.txt`. It installs the SDK from this repository (`-e ../..`), whose calls the player uses.
`pyarrow` and `pandas` are only needed for `--from-folder`; `requests` only for playback from the API.

All tools fall back to `CYBERWAVE_BASE_URL`, `CYBERWAVE_API_KEY`, `CYBERWAVE_MQTT_HOST`,
`CYBERWAVE_MQTT_PORT` and `CYBERWAVE_MQTT_TOPIC_PREFIX`; the flags below override them.

## Example

`<data-folder>` is a folder with the long Parquet layout the example recipe reads, one
folder per source and metric, one row per reading with the machine in the `machine` column:

```
year_month=24-03/plugin=plc_pub/metric=motor_temp/a_0.parquet
year_month=24-03/plugin=plc_pub/metric=power/a_0.parquet
...
```

1. Build the upload zip:

   ```bash
   python make_zip.py <data-folder> recipes/example.json plant_line1_2024-03_timeseries.zip
   ```

2. Upload it in the UI: *Datasets → Upload Dataset → Upload zip*. Note the dataset uuid.

3. Wait for the import to finish: the dataset card then shows the kind "Time series";
   the dataset's Playground tab shows the time range, the counts and the first channels.

4. Bind the twins. Give each machine twin its **Identifier in datasets** (`machine=7`, …)
   and press **Bind from dataset**, or from Python
   `cw.twins.set_thing_id(twin_uuid, "machine=7")` and
   `cw.environments.auto_bind(env_uuid, dataset_uuid)`: the recipe's `slots` template
   binds `motor_temperature`, `total_power` and the other slots it names
   ([Sensor bindings](https://docs.cyberwave.com/feature-reference/environment-editor/sensor-bindings#bind-from-dataset)).
   Open the environment in **Replay** mode to look at the recorded data on the twins.

5. Publish the data. The script plays one hour at 60× (one message per twin per second)
   as Live readings; open the environment in **Live** mode and select a machine twin: the
   **Live values** section shows its values as they arrive:

   ```bash
   python player.py --environment <env-uuid> --api-key <api-key> \
     --start 2024-03-12T05:00:00Z --end 2024-03-12T06:00:00Z --speed 60
   ```

   The broker comes from `CYBERWAVE_MQTT_HOST`, `CYBERWAVE_MQTT_PORT` and
   `CYBERWAVE_MQTT_TOPIC_PREFIX`, or `--mqtt-host`, `--mqtt-port` and `--topic-prefix`.

   `--affect simulation` publishes the same rows as the simulation's values instead
   (`source_type: sim`): they count only while a simulation of the environment runs.
   `--loop` restarts at `--start`; `--twin` and `--skip-twin` choose the twins (names or
   uuids), for example to leave out a machine that another script publishes.

## Player details

- Bindings: every slot of the chosen twins whose `metadata.data_sources[slot]` has a channel
  attached, grouped by dataset; `--dataset` keeps only the bindings of that dataset. The
  binding's other keys (`label`, `unit`, `type`, `allow_type_mismatch`) do not matter to the
  player; `unit` is sent with the reading when the binding has one.
- Rows: `GET /api/v1/datasets/{uuid}/timeseries/rows`
  ([read rows](https://docs.cyberwave.com/feature-reference/datasets/timeseries#read-rows)) in windows of 60 ticks
  of playback (`tick × 60 × speed` data seconds). The next window is fetched while the
  current one plays; a `truncated` response halves the window.
- Messages: per tick one message per twin with only the slots that got a new reading, sent with
  `cw.mqtt.publish_values` (the call behind `twin.publish`): `source_type` (`edge` for Live, `sim`
  for Simulation), a wall-clock float `timestamp` and each slot under `metrics` as a reading
  `{"value", "at", "unit"?}`. The range plays as if it
  happened now: `at` is the wall time the row is played at (`start` maps to the moment the
  player starts, and data time runs `--speed` times faster), so Live values, the latest
  values, workflow windows and Replay see current values. `--keep-data-time` sends the
  row's own data time instead. That is the message `twin.publish` sends; nothing
  marks the values as recorded.
  Never more than one message per second per twin (`--tick` is at least 1).
- First tick: sent `--warmup-batch` twins at a time (default 50), `--warmup-pause` seconds apart (default 5). The
  broker authorizes each topic on a client's first message to it, and a thousand new topics at once can stall
  delivery long enough to drop the connection and lose what it queued. Later ticks go out whole.

## Offline dry run

Plays straight from a local folder and prints the messages instead of publishing. No
backend, broker or API key is needed:

```bash
python player.py --from-folder <data-folder> --recipe recipes/example.json \
  --bindings bindings/example.json \
  --start 2024-03-12T05:00:00Z --end 2024-03-12T05:03:00Z --speed 600 --dry-run
```

A bindings file maps twin names (or uuids) to slot → channel:

```json
{"filler-1": {"motor_temperature": "plc/motor_temp/machine=7", "total_power": "plc/power/machine=7"}}
```

With `--environment` the names are resolved to twin uuids and, without `--dry-run`, the
messages are published; `--from-folder` also works with bindings read from the twins. The
local reader supports Parquet files, the `long` layout and signal templates over path fields;
`scale` and `offset` from the recipe are applied and units come from its `signals` annotations.
