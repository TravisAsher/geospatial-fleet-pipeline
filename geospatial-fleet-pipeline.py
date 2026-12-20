# -*- coding: utf-8 -*-
"""
Created on Fri Aug 28 17:55:41 2026

Title: Geospatial Fleet Pipeline: Vector Data & Pipeline Automation

Scenario: A logistics client has a folder full of messy, unstandardized CSV files containing 
vehicle delivery coordinates (GPS tracking). They need a hands-free script that cleans this data 
and formats it for GIS software.

@author: tashe
"""

import csv
import numpy as np
import geopandas as gpd
import pandas as pd
import polars as pl
from pathlib import Path

# We want Pandas to limit column length to 22
pd.set_option("display.max_colwidth", 22)


# Raw tracking records representing unstandardized, messy input streams
mock_tracking_dataset = [
    # --- File/Batch 1: truck_A_20260828 ---
    {
        "source_batch": "truck_A_20260828",
        "records": [
            {"v_id": "TRUCK-A", "lat": 39.7684, "lon": -86.1581, "timestamp":
             "2026-08-28T08:00:00Z"},  # Valid (Indianapolis base)
            {"v_id": "truck_a", "lat": None, "lon": -86.1602, "timestamp": 
             "2026-08-28T08:05:00Z"},     # Missing latitude
            {"v_id": "TRUCK-A", "lat": 39.7712, "lon": -86.1555, "timestamp":
             "2026-08-28T08:10:00Z"},  # Valid
            {"v_id": "TRUCK-A", "lat": 999.0, "lon": -86.1520, "timestamp":
             "2026-08-28T08:15:00Z"},    # Extreme outlier typo
            {"v_id": "TRUCK-A", "lat": 39.7745, "lon": None, "timestamp":
             "2026-08-28T08:20:00Z"}       # Missing longitude
        ]
    },
    
    # --- File/Batch 2: truck_B_20260828 (Unstandardized Column Header Variations) ---
    {
        "source_batch": "truck_B_20260828",
        "records": [
            {"vehicle": "Truck_B", "latitude": 39.7901, "longitude": -86.1210, 
             "timestamp": "2026-08-28T08:02:00Z"}, # Shuffled names, valid
            {"vehicle": "TRUCK_B", "latitude": 45.0000, "longitude": -185.2500, 
             "timestamp": "2026-08-28T08:07:00Z"},# Out-of-bounds longitude
            {"vehicle": "Truck_B", "latitude": 39.7942, "longitude": -86.1185, 
             "timestamp": "2026-08-28T08:12:00Z"}, # Valid
            {"vehicle": "   ", "latitude": 39.7980, "longitude": -86.1150, 
             "timestamp": "2026-08-28T08:17:00Z"}     # Missing ID anomaly
        ]
    }
]


# The Corporate Master Canonical Blueprint
canonical_schema = {
    "v_id": ("v_id", "vehicle", "unit_id", "tracker_name"),
    "lat": ("lat", "latitude", "y_coord", "gps_lat"),
    "lon": ("lon", "longitude", "x_coord", "gps_lon"),
    "timestamp": ("timestamp", "time", "date_time", "logged_at")
}



# =================================================================================================
# %%PART 0: Converting our Raw Dictionary Data into a Workable Form
# =================================================================================================
# We will extract our data into two CSV files. 
    # First, we assign each separate CSV file to its respective records
assigned_batches={}
for batch in mock_tracking_dataset:
    batch_keys = list(batch.keys())
    assigned_batches[batch[batch_keys[0]]] = batch[batch_keys[1]]
    
    # Next, we will use csv.DictWriter() to write each item in our list of dictionary objects 
    #  into a CSV file. We use a for loop across each seperate "file" string and "items" list of
    #  dictionaries to pass the filepath and field names into the writer.
raw_dir = Path.cwd() / "data" / "raw"
raw_dir.mkdir(parents=True, exist_ok=True)
for file, items in assigned_batches.items():
    script_dir = raw_dir
    csv_file_path = script_dir / file
    keys = list(items[0].keys())
    with open(f"{csv_file_path}.csv", "w", newline="") as new_file:
        writer = csv.DictWriter(new_file, fieldnames = keys)
        writer.writeheader()
        writer.writerows(items)
        
# With all of our CSV files extracted from the raw data stored safely in our project folder, 
#  we can begin our tasks


# =================================================================================================
# END PART 0
# =================================================================================================
# %%===============================================================================================



# =================================================================================================
# %%PART 1: Pandas Implementation with Pandas DataFrame Objects
# =================================================================================================

# %%% Task 1: We will perform a uniformization and cleaning of our data
# Before we begin, we will define the `canon_schema_invert` function that inverts the keys and
#  iterable values of a dictionary; then define the `canon_schema_translate_df()` function that 
#  uses the previous function to replace any instance of non-canonical keys with the canonical
#  schema
def canon_schema_invert(canonical_schema):
    """
    Takes a dictionary as input and returns the inverted schema.

    Parameters
    ----------
    canonical_schema : dict
        A dictionary mapping canonical column names (keys) to iterables of alias names (values),
        e.g., {"user_id": ["uid", "id"]}.

    Returns
    -------
    flat_rename_map : dict
        Returns the passed dictionary with its iterable values as keys and its keys as values.
    """
    flat_rename_map = {}
    for canonical_key, aliases in canonical_schema.items():
        if isinstance(aliases, str): 
            aliases = [aliases]
        for alias in aliases:
            flat_rename_map[alias] = canonical_key  
    return flat_rename_map
# --- END FUNCTION ---------------------------------------------------------------------------

def canon_schema_translate_df(df, canonical_schema):
    """
    Takes a dataframe object (`df`) and a dictionary of iterable values (`canonical_schema`), uses
    `canon_schema_invert()` to invert the key-value pairs of `canonical_schema`, and renames the
    columns of `df` based on the inverted schema.
    
    Parameters
    ----------
    df : pd.DataFrame or pl.DataFrame
        A dataframe object with column names that all lie within the iterable values of one of the 
        passed dictionary keys.
    canonical_schema : dict
        A dictionary of iterable values whose keys are the canonical column name values.

    Returns
    -------
    pd.DataFrame or pl.DataFrame
        Returns the original dataframe `df` with columns renamed to the canonical schema.
    """
    if not isinstance(df, (pd.DataFrame, pl.DataFrame)):
        raise TypeError("Function only accepts Pandas or Polars DataFrame type objects as input.")
    flat_rename_map = canon_schema_invert(canonical_schema)
    if isinstance(df, pd.DataFrame):
        return df.rename(columns=flat_rename_map)
    elif isinstance(df, pl.DataFrame):
        return df.rename(flat_rename_map, strict=False)
# --- END FUNCTION ---------------------------------------------------------------------------

# We use the Path method .glob() with "pattern" parameter equal to a string with preceding 
#  wildcard character (`*`) and ending in ".csv" from our `raw_dir` filepath
csv_files = list(raw_dir.glob(pattern= "*.csv"))

# We now wish to create a master Pandas dataframe from all of these CSV files. We will loop 
#  through the csv_files path list, assign a Pandas DataFrame object to each CSV in our directory
#  folder, add a new field "source_file" to assign the unique source file of each entry to, and
#  finally append them all to a list
data_chunks = []
for path in csv_files:
    df = pd.read_csv(path)
    # We clean the column headers using canon_schema_translate_df()
    df = canon_schema_translate_df(df, canonical_schema)
    source = path.stem
    df["source_file"] = source
    data_chunks.append(df)

df_pd = pd.concat(data_chunks, ignore_index=True)


# %%% Task 2. We will perform a uniformization and cleaning of our data:
    # (a) Filter out bad data (e.g., missing coordinates, coordinates outside a realistic bounding
    #       box).
    # We have a few different things to consider for this subtask. First, we consider the absence
    #  of values or missing values. Because both lat and lon are already of the float64 type, we 
    #  can make use of the .dropna() method to take care of their missing values (a missing
    #  coordinate is an unfixable issue). Lastly, a "missing" value in v_id is a fixable issue, 
    #  so we are going to disclude it from .dropna() and fix at afterwards.
    # We then wish to discard coordinate values that are "outside a realistic bounding box".
    #  I will call these such values "aberrations", and I will write a function to purge them 
    #  based on median values and the Median Absolute Deviation (MAD). As we recall, MAD is 
    #  defined by (1) finding the median of the dataset, (2) calculating the absolute differences
    #  between the median and each element of the dataset, and (3) selecting the median value 
    #  in this list of absolute differences.
    # We first define our aberration-detecting function. It will return a numpy array of boolean
    #  values as output
def mad_thresh_nan(df):
    """
    Takes a dataframe object (`df`) of numerical dtypes, calculates the median absolute deviation
    (MAD) (`mad`) for each column, creates a mask that checks if every entry of `df` is within 
    the closed interval of the magnitude of `4*mad` centered on the column median (`master_med`),
    and then checks if the negation of that mask occurs across any value in that row. Returns a
    bool array of length corresponding to the number of rows of `df`. Note that any row containing
    a `NaN` value will be automatically marked as an aberration row. This returned array would be
    useful to apply as a conditional mask to "unselect" rows.
    
    Parameters
    ----------
    df : pd.DataFrame or pl.DataFrame of numerical dtypes
        A dataframe `df` whose columns are all of numerical type.

    Returns
    -------
    aberration_check : bool array
        A boolean array indicating whether or not the row contains a value that lies outside of
        the 4*MAD threshold.
    """
    arr = np.asarray(df)
    if not np.issubdtype(arr.dtype, np.number):
        raise TypeError("Calculations can only be performed on numeric data types.")
    # Calculation of `np.nanmedian` across `axis=0` corresponds to calculating over columns
    master_med = np.nanmedian(arr, axis=0)
    abs_dist = np.abs(arr - master_med)
    mad = np.nanmedian(abs_dist, axis=0)
    thresh_interval = (master_med - 4*mad, master_med + 4*mad)
    low, high = thresh_interval
    mask = (arr >= low) & (arr <= high)
    # Application of `~mask` across `axis=1` corresponds to calculating across rows
    aberration_check = (~mask).any(axis=1)
    return aberration_check
# --- END FUNCTION ---------------------------------------------------------------------------
    
    # Our workflow is thus established: utilize the subsetted `.dropna()` method --> calculate
    #  aberration values and drop rows with any --> fill-in missing v_id columns

df_pd = (
    df_pd
    # We use .pipe to take the active dataframe and pass it to be used into .dropna so that it
    #  behaves similarly to how lambda works inside of .assign {as in, the first variable of 
    #  lambda passed is taken to be the current, active dataframe}
    .pipe(lambda df: df.dropna(subset=df.loc[:, ~df.columns.isin(["v_id"])].keys()))
    .loc[lambda df: ~mad_thresh_nan(df.select_dtypes(include=['number']))]
    .assign(v_id = lambda df: 
            np.where(df["v_id"].str.match(r"^ +$", na=True), df["source_file"]
                     .str.extract(r"(^truck_[a-zA-Z]+)_").iloc[:, 0],df["v_id"]))
    )
    
    # (b) Clean existing data to make it more “uniform” (e.g. make all latter lowercase, convert
    #       timestamp column to datetime, etc).
    # Looking at our current dataframe, we need to coerce timestamp to the datetime data type. 
    #  Next we need to change the values of v_id to have identical syntax. To this end, we are 
    #  going to (1) make all values lowercase, and (2) replace truck A's instances of hyphens (`-`)
    #  with underscores (`_`) to make the column more uniform. 
    # Our workflow: coerce timestamp column to datetime type --> coerce all of v_id column 
    #  entries to lowercase --> replace hyphen instances with underscore instances instead
df_pd = (
    df_pd
    .assign(timestamp = lambda df: pd.to_datetime(df["timestamp"]), 
            v_id = lambda df: df["v_id"].str.lower().str.replace("-","_"))
    )

# We store a copy for the dataframe here to compare to our Polars approach later
df_pd_copy = df_pd
    

# %%% Task 3: Convert the cleaned DataFrame into a spatial object using geopandas.
# This is a very straightforward task. To convert to a spatial object using geopandas, what we 
#  need is our dataframe, a tuple of latitude and longitude values, and a CRS. We can make the
#  tuple, and for our CRS, because our raw data represent standard GPS tracking points, they exist
#  as unproject degrees of longitude and latitude. The canonical baseline code for this is WGS84,
#  which corresponds to the passed code: "EPSG:4326"
xy = gpd.points_from_xy(df_pd["lon"], df_pd["lat"])
gdf = gpd.GeoDataFrame(df_pd, geometry=xy, crs="EPSG:4326")


# %%% Task 4: Reproject the data from GPS coordinates (WGS84) to a local projected coordinate 
#       system (like UTM) to calculate tracking distances in meters.
# What we want to do is the following: find a UTM zone that best fits our dataset. To do this, we
#  will first create a bounding box for our GeoDataFrame. Next, we will calculate the centerpoint 
#  of our bounding box (the "geographic center"). Using these center values, we will calculate UTM
#  Zone numeric value from the center longitude and whether the zone is north or south of the
#  equator. Finally, we will produce the EPSG value from the UTM Zone.
# Our procedure is as follows: we will create a function that takes a GeoDataFrame as input,
#  calculates it's bounding box, {returns an error if "UTM dismissal" conditions are met}, finds 
#  the geographic center of the bounding box, finds the UTM Zone number value from the center
#  longitude, determines if the UTM Zone is north or south of the equator, converts the UTM zone 
#  to an EPSG value, and returns it as a string of the form `r"EPSG:32[6|7][1-9]{2}"' as the
#  reprojected crs.

def reproject_to_UTM(gdf, width_threshold = 6, equator_threshold = 0.5):
    """
    This function takes in a Pandas GeoDataFrame object and checks various conditions to see if 
    a UTM projection is an appropriate choice for the GeoDataFrame. If a UTM projection is to be 
    deemed appropriate for the input, then the function will determine that specific UTM and
    perform the reprojection onto the GeoDataFrame input.
    
    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        A Pandas GeoDataFrame object that is to be reprojected.
    width_threshold : float, optional
        A float value that represents the maximum width allowed for the GeoDataFrame object in
        degrees of longitude. The default is 6.
    equator_threshold : float, optional
        A float value that represents the maximum span allowed for the GeoDataFrame object in
        degrees of latitude when crossing the equator. The default is 0.5.

    Returns
    -------
    reprojected_input : gpd.GeoDataFrame
        The reprojection of the input Pandas GeoDataFrame object.
    """
    # Restricts all inputs to either Pandas DataFrame objects or subclasses thereof
    if isinstance(gdf,pd.DataFrame):
        # Catches the single instance where `gdf` passes above but is unsuitable for our function
        if not isinstance(gdf,gpd.GeoDataFrame):
            raise TypeError("Please convert your Pandas DataFrame object into a GeoPandas"
                            " GeoDataFrame object.")
    # Eliminates all unacceptable input values
    else:
        raise TypeError("This function only accepts GeoPandas GeoDataFrame objects as input.")
    # We calculate our geodataframes bounding box. If certain conditions are met, our function 
    #  will raise an error. Our three conditions are (1: "width limit") spilling over the 
    #  longitude line, (2: "latitude limit") being too close to the poles, and (3: "equator gap")
    #  significantly spanning both sides of the equator. Further defining (3), we have 2 further
    #  conditions to follow: if miny<0<maxy, then if (i) maxy - miny > threshold, OR (ii) 
    #  [(miny < -0.25) AND (maxy > 0.25)], our input is rejected from our function.
    minx, miny, maxx, maxy = gdf.total_bounds
    # 1: "width limit" check
    if maxx - minx > width_threshold:
        raise ValueError("The dataset cross-section is too wide for UTM. Please use a "
                         "continental equal-area projection instead.")
    # 2: "latitude limit" check
    if maxy > 84 or miny < -80:
        raise ValueError("The dataset lies too close to the absolute poles. Please use the"
                         " Universal Polar Stereographic Projection (UPS) instead.")
    # 3: "equator gap" check
    if miny < 0 < maxy:
        if maxy - miny > equator_threshold or (miny < -0.25 and maxy > 0.25):
            raise ValueError("The dataset significantly spans both sides of the equator, which"
                             " breaks UTM hemisphere math. To prevent massive distance "
                             "distortion, use a global equal-area grid or process each "
                             "hemisphere separately.")   
    # With the checks out of the way, we can now proceed
    center_lon = (minx+maxx)/2
    center_lat = (miny+maxy)/2
    zone_number = 1 + int(np.floor((180+center_lon)/6))
    direction = "N" if center_lat >= 0 else "S"
    print(f"Your GeoDataFrame should reproject to 'UTM Zone {zone_number}{direction}'. "
          "Converting to EPSG...\n")
    EPSG = f"EPSG:326{zone_number:02d}" if direction == "N" else f"EPSG:327{zone_number:02d}"    
    reprojected_input = gdf.to_crs(EPSG)
    print(f"Your new crs is `{EPSG}`.\n")
    return reprojected_input
# --- END FUNCTION ---------------------------------------------------------------------------

gdf = reproject_to_UTM(gdf)


# %%% Task 5: Perform a nested chronological sort (sorting by v_id and timestamp) to establish
#       clear, sequential paths for each unique truck.
# The procedure is simple: we will call the .sort_values() method and pass the 2-tuple containing
#  v_id and timestamp to the `by` keyword argument. We make sure to sort by v_id first in order to
#  keep those values together.

gdf = (
       gdf
       .sort_values(by = ["v_id", "timestamp"])
       )


# %%% Task 6: Compute sequential time and distance gaps between consecutive tracking points
#       grouped by v_id, convert these values into miles per hour (MPH), and filter out any 
#       velocity calculation that exceeds a reasonably high threshold to eliminate telemetry
#       glitches.
# We are going to create three new columns: the first will cover the time since the last point in
#  the progression sequence, the second will be the distance elapsed since the last point in the
#  progression sequence, and the third will be the current mph at the point based on these two new
#  columns. We will make sure that calculations are done only for points within the same v_id
#  sequence, so our calculations will be grouped by v_id. Finally, to make sense, these 
#  calculations require two points (previous point, current point), meaning that we will have to
#  skip calculating these values for the first sequential point in each group.

def row_speed_calc(geoframe, time_col = "timestamp", speed = "mph", group = None):
    """
    Creates a new speed variable using the passed GeoDataFrame object's geometry and time data
    (time_col). By default, this procedure will calculate this new speed for each row by comparing
    that row's geometry/time_col values to the respective column's value in the previous row. If
    passed a column value to aggregate data by (group), then the new speed value for a given row
    will restrict calculation to the row's respective group value; this is important to avoid
    calculating a junk speed value that jumps from end of one specific route to the start of a
    separate route.

    Parameters
    ----------
    geoframe : gpd.GeoDataFrame
        A GeoPandas GeoDataFrame object for which a speed column is to be calculated.
    time_col : str, optional
        The column name of `geoframe` that contains the time values for the GeoDataFrame. The
        default is "timestamp".
    speed : str, optional
        The desired units to use for the speed calculation. Accepted values are "m/s", 
        "meters/sec", "meters/second", "mps", "km/h", "km/hour", "kilometers/hour", "kmph", "kph",
        or "mph". The default is "mph".
    group : str, optional
        The column name of `geoframe` to group the speed calculation by. It is recommended that the
        route grouping values are passed here. The default is None.

    Returns
    -------
    geoframe : gpd.GeoDataFrame
        Returns the original geodataframe with added columns for change in distance (`delta_dist`),
        change in time (`delta_time`), and speed at a given point (row value) 
        (`speed_mps`, `speed_kmh`, or `speed_mph`).
    """
    if group is None:
        compare_geom = geoframe["geometry"].shift(1)
        compare_time = geoframe[time_col].shift(1)
    else:
        compare_geom = geoframe.groupby(group)["geometry"].shift(1)
        compare_time = geoframe.groupby(group)[time_col].shift(1)
    if speed in ["m/s", "meters/sec", "meters/second", "mps"]:
        time_conv_constant = 1
        speed_col_name = "speed_mps"
    elif speed in ["km/h", "km/hour", "kilometers/hour", "kmph", "kph"]:
        time_conv_constant = (1/1000) * (3600/1)
        speed_col_name = "speed_kmh"
    else:
        time_conv_constant = (1/1609.34) * (3600/1)
        speed_col_name = "speed_mph"
    # We build our single dictionary with multiple keys to unpack for `.assign()` later
    #   The benefit? Keys are string names (for definition)), and the values are raw series/lambda
    #   functions
    bulk_columns = {
        "delta_dist": geoframe.distance(compare_geom),
        "delta_time": (geoframe[time_col] - compare_time).dt.total_seconds(),
        speed_col_name: lambda frame: 
           (frame["delta_dist"]/frame["delta_time"])*time_conv_constant
        }
    # We use a dictionary unpacking to assign to each key their corresponding value
    geoframe = geoframe.assign(**bulk_columns)
    return geoframe
# --- END FUNCTION ---------------------------------------------------------------------------

gdf = row_speed_calc(gdf, group="v_id")

# We now wish to eliminate values that are moving at speeds that exceed a reasonably high 
#  threshold. I go into detail on my selection reasoning with the .README file for this repository.

# What we want to do: create a threshold value. Compare threshold value to speed_mph; if 
#  speed_mph >= threshold, we eliminate the row from the dataset (note that speed_mph = NaN will
#  pass this condition and NOT be eliminated; we'll have to fix for this); we will also save the
#  index of the abnormal row to check for additional passes. We will

threshold = 85
def abnormal_row_speed(gdf, threshold=100, time_col = "timestamp", speed_col= "speed_mph", 
                       group = None):
    """
    Takes a GeoPandas GeoDataFrame object with `time_col` time column and `speed_col` speed column,
    determines if any entries of `speed_col` have magnitude exceeding or equal to `threshold`, and 
    returns the geodataframe with aberrant entries removed. Note that the nature of this process
    means that every time an aberrant value is encountered, all of the successive row values for 
    `speed_col` must be recalculated.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        A GeoPandas GeoDataFrame object containing a speed column for which it is desired to remove
        values whose magnitude exceeds a given threshold value.
    threshold : int or float, optional
        The value of the magnitude a speed value must be to be considered aberrant. The default 
        is 100.
    time_col : str, optional
        The column name of `gdf` that contains the time values for the GeoDataFrame. The default 
        is "timestamp". 
    speed_col : str, optional
        The column name of `gdf` that contains the speed values for the GeoDataFrame. The default 
        is "speed_mph".
    group : str, optional
        The column name of `gdf` to group the speed calculation by. It is recommended that the
        route grouping values are passed here. The default is None.

    Returns
    -------
    gdf : gpd.GeoDataFrame
        Returns an updated GeoDataFrame with aberrant calculated speed values removed and every 
        subsequent post-aberration speed values (constrained by `group`, if passed) recalculated.
    abnormal_row_index : list
        Returns a list of the index of the row values where aberrant speeds were observed.
    """
    abs_thresh = np.abs(threshold)
    # 1. Initialize a clean, flat list to serve as your permanent audit log
    abnormal_row_index = []
    # 2. Establish your initial search array of target anomalies
    current_abnormal_index = gdf.index[gdf[speed_col].abs() >= abs_thresh].astype(int).tolist()
    k = 0
    # 3. Enter the recursive patching loop
    while len(current_abnormal_index) > 0:
        # Isolate and log ONLY the very first tracking point breaching the limit
        first_aberration = current_abnormal_index[0]
        abnormal_row_index.append(first_aberration)
        
        # Drop the first aberration from the active table workspace cleanly
        gdf = gdf.drop(index=first_aberration)
        
        # Recompute the relative step links (the next row automatically looks back to the old
        # point)
        
        
        if group is None:
            compare_geom = gdf["geometry"].shift(1)
            compare_time = gdf[time_col].shift(1)
        else:
            compare_geom = gdf.groupby(group)["geometry"].shift(1)
            compare_time = gdf.groupby(group)[time_col].shift(1)
        
        gdf = gdf.assign(
            delta_dist = gdf.distance(compare_geom), 
            delta_time = (gdf[time_col] - compare_time).dt.total_seconds(), 
            **{speed_col: lambda df: ((df["delta_dist"] / df["delta_time"]) 
                                      * (1 / 1609.34) * (3600 / 1))}
        )
        
        k += 1
        # Refresh the scan array to verify if any domino tracking points fail the new bridge math
        current_abnormal_index = gdf.index[gdf[speed_col].abs() >= abs_thresh].astype(int).tolist()
        
        # Safety breakout wall
        if k > 50:
            print("Loop aborted: Infinite cascade loop detected.")
            break
        
    return gdf, abnormal_row_index
# --- END FUNCTION ---------------------------------------------------------------------------
    
gdf, abnormal_rows = abnormal_row_speed(gdf, threshold = threshold, group = "v_id")


# %%% Task 7: Export the final cleaned data as a single standardized GeoJSON or Geopackage file.
# We will utilize the `to_file()` method of GeoPandas GeoDataFrame objects for this task. For
#  our path, we will define `output_dir` as a subfolder "output" of our current working directory 
#  to write the new GeoJSON file to.

output_dir = Path.cwd() / "output"
output_dir.mkdir(parents=True, exist_ok=True)
export_path = output_dir / "Part1_cleaned_geopandas.geojson"
gdf.to_file(export_path)


# =================================================================================================
# END PART 1
# =================================================================================================
# %%===============================================================================================



# =================================================================================================
# %%PART 2: Polars Implementation with Polars LazyFrame Objects
# =================================================================================================
# We will make use of Polars lazy evaluation to complete the first two tasks using Polars 
#  LazyFrame objects, then convert to a GeoPandas GeoDataFrame object in the third (and final) task.


# %%% Task 1: Read all CSV files from a specific folder using polars.
# Our approach is different this time than last time: we are going to need to proceed as building
#  not new dataframes but the updating of a "blueprint". We will begin by inverting our
#  `canonical_schema` dictionary with iterable values in order to have a canonical column rename
#  dictionary.

flat_rename_map = canon_schema_invert(canonical_schema)

# However, we note that, even though it is true that in Pandas, if you pass a massive dictionary 
#  to `.rename(columns=...)`, it silently ignores any keys that aren't specific in that dataframe.
#  However, in Polars, `.rename()` is strict: if a key that does not exist in the current file's
#  schema is passed, it will cause an error. We hence take a quick peek at the headers (which will
#  not alter our data), and use a dictionary comprehension to create a dictionary that caters to
#  the canonical scheme inversion for our specific data. We use a loop to do one single file read
#  at a time
lazy_chunks = []
for path in csv_files:
    available_headers = pl.read_csv(path, n_rows=0).columns
    file_specific_rename = {k: v for k, v in flat_rename_map.items() if k in available_headers}
    # We now define this temp lf through a `scan_csv` at the path, rename it for this specific
    #  file's schema rename, then assign a new column "source_file" to take the path.stem and 
    #  assign it to the "source_file" column.
    lf = ( 
        pl.scan_csv(path)
        .rename(file_specific_rename)
        .with_columns(pl.lit(path.stem).alias("source_file"))
         )
    lazy_chunks.append(lf)

# What we have created is a sort of "custom instruction step" for our future lazy construction 
#  at the execution of `.collect()`. This will be our intial state for our lazyframe instructions.
#  Though we still have these as unexecuted lazyframes, they contain the instructions detailed
#  above. We finish by using `.concat()` to collect them into one lazyframe object. However, 
#  unlike `pd.concat()` which defaults to matching columns by their label, `pl.concat()` defaults
#  to `how="vertical"`, which requires every LazyFrame to have the corresponding column names *in
#  the exact same postional order* and matching data types. `how="diagonal"` tells Polars to align
#  columns by name just like Pandas does.
lf = pl.concat(lazy_chunks, how="diagonal") 

    
# %%% Task 2: We will perform a uniformization and cleaning of our data utilizing a `Polars` chain
#       to: filter out bad data (e.g., missing coordinates, coordinates outside a realistic 
#       bounding box) and clean existing data to make it more "uniform" (e.g. make all latter
#       lowercase, convert timestamp column to datetime, etc).
# We now need to come up with instructions that will filter out missing coordinates, unrealistic
#  coordinates, changes timestamp to datatime type, and normalizes the v_id column.
    # To convert timestamp to datetime: `.with_columns(pl.col("timestamp").str.to_date())`
    # To filter out missing coordinates: `.drop_nulls(subset=["lat","lon"])`
    # To reassign v_id column: `.when(pl.col("v_id").str.match(r"^ +$") |
    #  pl.col("v_id").is_null())).then(pl.col("source_id").str.extract(r"(^truck_[a-zA-Z]
    #  +)_")).otherwise(pl.col("v_id")).str.to_lowercase().str.replace("-","_")`
# To filter our unrealistic coordinates, we can't make use of `mad_thresh_nan()`, as it will 
#  break our lazy chain. We will get around this by composing the same pieces using purely 
#  `Polars` expressions and then using `.filter()` to perform a boolean filtering

coord_cols = pl.col(["lat","lon"])  # Coordinate columns as input
median_expr = coord_cols.median()   # Median applied over columns
mad_expr = (coord_cols - median_expr).abs().median()    # Magnitude of each coord from col median

# We perform the entire chain:
lf = (
      lf
      # 1. We finish the boolean masking procedure
      .filter(
          pl.all_horizontal(    # Application of input across all rows
              (coord_cols >= median_expr - 4 * mad_expr)
              & (coord_cols <= median_expr + 4 * mad_expr)
                            )   # Checks if rows have *all* values within the 4*MAD threshold
          )
      # 2. We perform the remainder of data cleaning
      .with_columns(pl.col("timestamp").str.to_datetime(time_zone="UTC", strict=False))
      .drop_nulls(subset=["lat","lon"])
      .with_columns(v_id = pl
                    .when(pl.col("v_id").str.contains(r"^ +$") | pl.col("v_id").is_null())
                    .then(pl.col("source_file").str.extract(r"(^truck_[a-zA-Z]+)_"))
                    .otherwise(pl.col("v_id")).str.to_lowercase().str.replace("-","_"))
      )

# We will print out the explanation for how our Polars LazyFrame will optimize its calculations:
print(lf.explain())


# %%% Task 3: Execute the lazy evaluation of the Polars LazyFrame chain and then convert the
#       resultant cleaned DataFrame into a spatial object using geopandas.
# We will `.collect()` our Polars LazyFrame, use `lon` and `lat` to calculate spatial geometry, 
#  and then convert directly to a `Pandas` GeoDataFrame

# 1. Trigger the optimized Polars logical graph to fetch the cleaned eager data
df_polars_clean = lf.collect()

# 2. Build the spatial coordinate geometry array directly from Polars columns
pt2_spatial_geometry = gpd.points_from_xy(df_polars_clean["lon"], df_polars_clean["lat"])

# 3. Initialize the official GeoPandas GeoDataFrame with unprojected WGS84 coordinates
df_polars_to_pandas = df_polars_clean.to_pandas()
gdf_from_polars = gpd.GeoDataFrame(df_polars_to_pandas, geometry = pt2_spatial_geometry, crs="EPSG:4326")


# %%% Task 4: Reproject the data from GPS coordinates (WGS84) to a local projected coordinate system (like UTM) to calculate tracking distances in meters.
# We can strictly use our `reproject_to_UTM()` function above as-is for this task:
gdf_from_polars = reproject_to_UTM(gdf_from_polars)


# %%% Task 5: Perform a nested chronological sort (sorting by v_id and timestamp) to establish
#       clear, sequential paths for each unique truck.
# Just as before, we make use of the `sort_values()` method of Pandas
gdf_from_polars = (
       gdf_from_polars
       .sort_values(by = ["v_id", "timestamp"])
       )


# %%% Task 6: Compute sequential time and distance gaps between consecutive tracking points 
#       grouped by v_id, convert these values into miles per hour (MPH), and filter out any 
#       velocity calculation that exceeds a reasonably high threshold to eliminate telemetry
#       glitches.
# We will make use of our proceedings as we did above: GeoPandas `shift()` method (grouped by
#  `v_id`), followed by the `.assign()` method, and ending with use of the `abnormal_row_speed()`
#  function

gdf_from_polars = row_speed_calc(gdf_from_polars, group="v_id")

threshold = 85
gdf_from_polars, polars_abnormal_rows = abnormal_row_speed(
    gdf_from_polars, threshold=threshold, group = "v_id")

    
# %%% Task 7: Export the final cleaned data as a single standardized GeoJSON or Geopackage file.
# We will utilize the `to_file()` method of GeoPandas GeoDataFrame objects for this task. For our
#  path, we will once again utilize `output_dir` as our export destination for our GeoJSON file.
export_path = output_dir / "Part2_cleaned_geopandas.geojson"
gdf_from_polars.to_file(export_path)


# =================================================================================================
# END PART 2
# =================================================================================================
# %%===============================================================================================