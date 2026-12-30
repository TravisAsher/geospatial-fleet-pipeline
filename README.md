# Geospatial Fleet Pipeline

A logistics client has a folder full of messy, unstandardized CSV files containing vehicle delivery coordinates (GPS tracking). They need a hands-free script that cleans this data and formats it for GIS software.

## Quick Access and Formats
* **`Project_Specification_geospatial-fleet-pipeline.html`:** [Open Live Project Specification (HTML)](https://travisasher.github.io/geospatial-fleet-pipeline/Project_Specification_geospatial-fleet-pipeline.html)
* **`Project_Specification_geospatial-fleet-pipeline.pdf`:** [Download Printable Version (PDF)](./Project_Specification_geospatial-fleet-pipeline.pdf)
* **`Project_Specification_geospatial-fleet-pipeline.Rmd`:** [View RMarkdown Source (`.Rmd`)](./Project_Specification_geospatial-fleet-pipeline.Rmd)
* **`geospatial-fleet-pipeline.py`:** [View Production Pipeline (`.py`)](./geospatial-fleet-pipeline.py)

## Pipeline Overview
* **Schema Normalization**: Maps varying raw column headers (`vehicle`, `latitude`, `longitude`, etc.) to a single canonical schema (`v_id`, `lat`, `lon`, `timestamp`).
* **Data Cleaning & Spatial Outlier Filtering**: Drops missing coordinates, repairs blank vehicle IDs from source filenames, standardizes ID formatting and UTC timestamps, and removes extreme coordinate typos using a `4 * MAD` (Median Absolute Deviation) filter.
* **UTM Reprojection**: Automatically calculates the dataset's geographic center and reprojects from WGS84 (`EPSG:4326`) to the appropriate local UTM zone (`EPSG:32616` for Indiana) for accurate meter-based distance math.
* **Speed Anomaly Filtering**: Calculates point-to-point speeds (MPH) grouped by `v_id` and iteratively removes telemetry spikes at or above **85 MPH** (based on Indiana's 70 MPH rural interstate speed limit plus a 15 MPH tolerance buffer), recalculating subsequent segment speeds after each removal.
* **GIS Export**: Writes the cleaned datasets to `output/Part1_cleaned_geopandas.geojson` and `output/Part2_cleaned_geopandas.geojson`.

## Reasoning for Threshold Value for Aberrant Speed

To eliminate telemetry glitches, I needed to filter out records moving at speeds that are unreasonable or represent an aberration in a normal dataset. Ideally, I would have established a dynamic "soft maximum" by taking the maximum posted speed limit along all routes traveled per `v_id` group and adding a small buffer. Because I lacked road-network speed limit data, I defined a global **85 mph** threshold based on the following reasoning:
  
* **Jurisdiction:** The dataset falls within Indiana's geographic bounds (UTM Zone 16N), so I anchored the baseline to Indiana traffic values.
* **Baseline Speed Limit (70 mph):** The maximum speed limit on rural interstates in Indiana is 70 mph for passenger vehicles and 65 mph for commercial trucks. Because the dataset does not confirm whether all records come from commercial trucks, I used the 70 mph limit as the baseline.
* **Buffer Selection (+15 mph):** The Indiana Bureau of Motor Vehicles (BMV) point schedule designates 26+ mph over the posted limit as Indiana's highest severity tier for civil speeding violations (6 points, matching the point penalty of a base criminal reckless driving offense). Using a +26 mph buffer was excessive for filtering telemetry anomalies, as drivers collecting fleet data are unlikely to consistently exceed that threshold. Conversely, assuming a driver would **never** exceed the speed limit is unrealistic. I therefore selected a **15 mph** buffer above the 70 mph maximum as the cutoff for aberrant speed values, setting the final threshold at **85 mph**.

## Setup and Reproduction

1. **Environment and Dependencies:** Ensure `geopandas`, `pandas`, `polars`, and `numpy` are installed in your active Conda / Spyder environment.
2. **Input Data:** Confirm the raw tracking batch CSV files (such as `truck_A_20260828.csv` and `truck_B_20260828.csv`) are saved inside the expected input directory relative to the repository root.
3. **Run the Pipeline in Spyder:** Set the repository root as your Spyder working directory, open `geospatial-fleet-pipeline.py`, and execute:
   ```python
   runfile('geospatial-fleet-pipeline.py')
   ```
