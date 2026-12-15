"""

CS 230 Final Project: Cosmic Clues
Student: Zoi Petridou
Section: 5
Dataset: NASA Fireballs (nasa_fireballs.csv)
App: https://cosmic-clues.streamlit.app/
AI tool used: OpenAI ChatGPT

This app lets high school students investigate NASA fireball records through
three short missions. Students predict an answer and then examine the data.

Run locally: py -m streamlit run finalproject.py

"""

# #[DEPLOY]
# Link: https://cosmic-clues.streamlit.app/
# The Python file and NASA CSV are in the same project folder.
# I used a path based on this file's location so the data can be found
# both in VS Code and when the project runs on Streamlit Cloud.
# The app uses Streamlit, Pandas, and PyDeck for the interactive maps.
# Deployment issue encountered: When I first uploaded my project to GitHub, I accidentally
# forgot to include the nasa_fireballs.csv file. This meant
# that Streamlit could not access the data needed to run
# the application. I fixed this by uploading the CSV file
# to the same repository folder as finalproject.py.
# I also made sure to use a relative file path so the
# application could locate the dataset when deployed.

from pathlib import Path
import pandas as pd
import pydeck as pdk
import streamlit as st

st.set_page_config(page_title="Cosmic Clues", page_icon="☄️", layout="wide")
DATA_FILE = Path(__file__).parent / "nasa_fireballs.csv"
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@st.cache_data
def load_data():
    """Read and clean NASA fireball observations."""
    data = pd.read_csv(DATA_FILE)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    for column in ["energy", "impact-e", "lat", "lon", "vel", "alt"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["lat-dir"] = data["lat-dir"].astype("string").str.strip().str.upper()
    data["lon-dir"] = data["lon-dir"].astype("string").str.strip().str.upper()
    data = data.dropna(subset=["date"])
    data["year"] = data["date"].dt.year.astype(int)
    data["month"] = data["date"].dt.month.astype(int)
    # Southern latitudes and western longitudes must be negative for a map.
    data["latitude"] = data["lat"].where(data["lat-dir"] == "N", -data["lat"])
    data["longitude"] = data["lon"].where(data["lon-dir"] == "E", -data["lon"])
    # Only use known compass directions; never treat an unknown value as S/W.
    data.loc[~data["lat-dir"].isin(["N", "S"]), "latitude"] = float("nan")
    data.loc[~data["lon-dir"].isin(["E", "W"]), "longitude"] = float("nan")
    return data


# I use the same filtering function in all three missions. If a filter is not
# selected, its value is None and the function leaves that part of the data alone.
def filter_fireballs(data, year=None, min_energy=None, start_year=None, end_year=None):
    """Keep events matching the filters the student actually selected."""
    filtered = data
    if year is not None:
        filtered = filtered[filtered["year"] == year]
    if min_energy is not None:
        filtered = filtered[filtered["energy"] >= min_energy]
    if start_year is not None:
        filtered = filtered[filtered["year"] >= start_year]
    if end_year is not None:
        filtered = filtered[filtered["year"] <= end_year]
    return filtered


# #[INPUT_CHECK] AUGMENT
# I wanted students to be able to type a year, but that creates a problem if
# someone enters letters or a year that isn't in the dataset. The try/except
# catches something like "abc", and the if statement checks years like 1800.
# Instead of crashing, the app explains what went wrong and lets them retry.
def check_year(year_text, available_years):
    """Safely convert a typed year, with useful feedback for invalid entries."""
    try:
        year = int(year_text.strip())
    except (ValueError, TypeError, AttributeError):
        st.warning("Enter a whole year, such as 2025, or leave the box empty.")
        return None
    if year not in available_years:
        st.warning("There are no observations for that year. Choose a year in the dropdown instead.")
        return None
    return year


# #[LOOP_VS_PANDAS] AUGMENT
# Question: How many fireballs were recorded in each month of a chosen year?
# I wanted to make sure the monthly totals were actually right, so I compare
# two different approaches. The loop adds one for every event in each month,
# and Pandas groups the same records by month. For a month with no events,
# both methods should give 0. The final check compares all twelve months.
def monthly_counts_two_ways(year_data):
    # Method 1: Loop through rows' months and count using a dictionary.
    loop_counts = {month: 0 for month in range(1, 13)}
    for month in year_data["month"].dropna():
        loop_counts[int(month)] += 1

    # Method 2: Independently count observations with Pandas.
    pandas_counts = (year_data.groupby("month").size()
                     .reindex(range(1, 13), fill_value=0)
                     .sort_index())

    # Explicitly confirm every month's count agrees.
    match = all(loop_counts[month] == int(pandas_counts.loc[month])
                for month in range(1, 13))
    return loop_counts, pandas_counts, match


# #[MANUAL_CALC]  Method: IDENTIFY & EXPLAIN (extra credit)
# For counts such as {1: 2, 2: 6, 3: 4}, the loop updates the maximum
# 0 -> 2 -> 6 -> 6. pandas .max() must also return 6.
def maximum_monthly_count(loop_counts, pandas_counts):
    """Find a monthly maximum with a loop and compare it to Pandas .max()."""
    manual_max = 0
    for count in loop_counts.values():
        if count > manual_max:
            manual_max = count
    pandas_max = int(pandas_counts.max())
    return manual_max, pandas_max, manual_max == pandas_max


# #[DICT_DRIVEN] IDENTIFY & EXPLAIN
# This dictionary connects each dropdown choice to the right NASA column,
# its unit, and a short explanation. For example, choosing "Altitude" uses
# the "alt" column and shows "km" on the chart. This means the same chart
# can show different measurements without three separate sets of code.
MEASUREMENTS = {
    "Radiated energy": {
        "column": "energy", "unit": "10¹⁰ joules",
        "description": "Measured energy radiated by the fireball (in units of ten billion joules)."
    },
    "Estimated impact energy": {
        "column": "impact-e", "unit": "kilotons of TNT",
        "description": "Estimated total impact energy, expressed as an equivalent amount of TNT."
    },
    "Altitude": {
        "column": "alt", "unit": "km",
        "description": "Reported altitude of the fireball, in kilometers above Earth."
    }
}


# #[AI_REWRITE] REVISE / REWRITE (extra credit)
# ORIGINAL AI FUNCTION (commented out so it does not run):
# def find_velocity_counterexample(data):
#     usable = data.dropna(subset=["vel", "energy"]).sort_values("vel")
#     strongest_slower = None
#     for record in usable.itertuples(index=False):
#         if strongest_slower is not None:
#             if record.vel > strongest_slower.vel and record.energy < strongest_slower.energy:
#                 return strongest_slower, record
#         if strongest_slower is None or record.energy > strongest_slower.energy:
#             strongest_slower = record
#     return None
#
# REWRITTEN FUNCTION:
# I found the running-best-event approach hard to follow, so this version checks
# pairs of fireballs directly. The nested loops are longer to run but easier to
# explain: it looks for a slower event that released more radiated energy.
def find_velocity_counterexample(data):
    """Find two recorded events disproving 'faster always means more energy'."""
    # Only compare records with both measurements available.
    usable = data.dropna(subset=["vel", "energy"])

    # Go through each event as a possible slower fireball.
    for slower in usable.itertuples(index=False):
        # Compare it with each event that could be faster.
        for faster in usable.itertuples(index=False):
            # Return the first pair where faster speed has lower energy.
            if slower.vel < faster.vel and slower.energy > faster.energy:
                return slower, faster

    # If no pair meets both conditions, there is no counterexample here.
    return None


# #[REUSE_FUNC] REVISE / REWRITE (required skill)
# I reorganized the repeated mission introductions into one function.
# This one function introduces each of the three missions instead of repeating
# the same header, question and instructions in three places. The hint has a
# default value, so each mission can use the standard directions or change them.
# For example, calling show_mission_intro("Mission 1", "Which month?") shows
# that title, that question, and the standard prediction instructions.
def show_mission_intro(title, question, hint="Make a prediction, then reveal the NASA evidence. Try changing a filter and investigate again."):
    """Display a mission's title, question, and optional student instructions."""
    st.header(title)
    st.write(question)
    st.caption(hint)


def main():
    st.title("☄️ Cosmic Clues")
    st.caption("Every fireball tells a story.")
    st.write("Explore real NASA data, test your predictions, and uncover the science behind fireballs.")
    st.info("NASA records **observed detections**, not every fireball that occurred. Missing measurements and observation coverage can affect apparent patterns.")
    try:
        data = load_data()
    except (FileNotFoundError, ValueError, KeyError, pd.errors.ParserError) as error:
        st.error(f"The NASA data could not be loaded: {error}")
        st.stop()
    if data.empty:
        st.error("No usable fireball observations were found in the dataset.")
        st.stop()

    # #[LIST_COMP] IDENTIFY & EXPLAIN
    # The dropdown should only show years that exist in the NASA data.
    # This list comprehension turns the unique year values into integers,
    # and sorted() puts them in order. For example, if the data has 2024,
    # 2025, and 2025, the dropdown gets [2024, 2025].
    available_years = sorted([int(year) for year in data["year"].dropna().unique()])

    st.caption(f"NASA sample: {len(data):,} events, from {available_years[0]} through {available_years[-1]}.")
    tab1, tab2, tab3 = st.tabs(["🗓️ Mission 1 · When?", "🌎 Mission 2 · Where?", "🚀 Mission 3 · Physics myth"])

    with tab1:
        show_mission_intro("Mission 1: The monthly mystery", "Which month had the most **recorded** fireballs in a given year?")
        default_index = available_years.index(2025) if 2025 in available_years else len(available_years) - 1
        dropdown_year = st.selectbox("Choose a year", available_years, index=default_index, key="m1_year")
        typed_year = st.text_input("Or type a year (optional)", key="m1_typed",
                                   help="Try a year without data or text to see helpful input validation.")
        year = dropdown_year if not typed_year.strip() else check_year(typed_year, available_years)
        guess_month = st.selectbox("Your prediction: which month has the most detections?", MONTH_NAMES, key="m1_guess")
        reveal1 = st.checkbox("Reveal Mission 1 evidence", key="m1_reveal")
        if reveal1 and year is not None:
            year_data = filter_fireballs(data, year=year)
            if year_data.empty:
                st.info("No fireballs were recorded for that year in this dataset.")
            else:
                loop_counts, pandas_counts, counts_match = monthly_counts_two_ways(year_data)
                chart_data = pd.DataFrame({"Month": MONTH_NAMES,
                                           "Recorded fireballs": pandas_counts.to_list()}).set_index("Month")
                st.metric(f"Recorded fireballs in {year}", len(year_data))
                st.subheader(f"Monthly detections in {year}")
                st.bar_chart(chart_data, y="Recorded fireballs", x_label="Month",
                             y_label="Number of recorded fireballs", color="#F97316", width="stretch")
                max_manual, max_pandas, max_match = maximum_monthly_count(loop_counts, pandas_counts)
                busiest = [MONTH_NAMES[month - 1] for month, count in loop_counts.items() if count == max_manual]
                if guess_month in busiest:
                    st.success(f"Nice prediction! {guess_month} was tied for the highest count ({max_manual}).")
                else:
                    st.info(f"You predicted {guess_month}; the highest count was {max_manual} in {', '.join(busiest)}.")
                st.write("**Science takeaway:** These numbers represent recorded detections. A higher count does not prove that more fireballs actually occurred in that month.")
                if counts_match and max_match:
                    st.caption("Code verification: the monthly loop/dictionary and Pandas counts match; the manual maximum matches Pandas .max().")
                else:
                    st.error("A verification check failed; review the two counting methods.")
                with st.expander("Inspect monthly counts"):
                    st.dataframe(chart_data, width="stretch")
        elif not reveal1:
            st.caption("The monthly chart stays hidden until you reveal the evidence.")

    with tab2:
        show_mission_intro("Mission 2: Fireballs around Earth", "Are NASA fireball detections limited to a single hemisphere?")
        min_energy = st.number_input("Minimum radiated energy (× 10¹⁰ joules)", min_value=0.0,
                                     max_value=float(data["energy"].max()), value=5.0, step=1.0, key="m2_energy")
        hemisphere_guess = st.radio("Your prediction", ["Only one hemisphere", "Both Northern and Southern Hemispheres"], key="m2_guess")
        reveal2 = st.checkbox("Reveal Mission 2 evidence", key="m2_reveal")
        if reveal2:
            filtered = filter_fireballs(data, min_energy=min_energy)
            locations = filtered.dropna(subset=["latitude", "longitude"])
            locations = locations[locations["latitude"].between(-90, 90) & locations["longitude"].between(-180, 180)]
            st.metric("Matching events with usable locations", len(locations))
            if locations.empty:
                st.warning("No events match this threshold with usable coordinates. Try lowering the energy threshold.")
            else:
                northern = int((locations["latitude"] > 0).sum())
                southern = int((locations["latitude"] < 0).sum())
                equator = int((locations["latitude"] == 0).sum())
                in_both = northern > 0 and southern > 0
                prediction_correct = (hemisphere_guess == "Both Northern and Southern Hemispheres") == in_both
                st.success("Your prediction matches these records!" if prediction_correct else "The recorded evidence differs from your prediction.")
                left, right = st.columns(2)
                left.metric("Northern Hemisphere", northern)
                right.metric("Southern Hemisphere", southern)
                if equator:
                    st.caption(f"Additional records at exactly 0° latitude: {equator}.")
                st.subheader("NASA fireball locations")
                # PyDeck gives the map its own marker style and hover details.
                map_data = locations[["latitude", "longitude", "energy", "date"]].copy()
                map_data["date_label"] = map_data["date"].dt.strftime("%Y-%m-%d")
                map_data["energy_label"] = map_data["energy"].map(lambda value: f"{value:g}")
                # Markers get slightly larger for higher-energy detections.
                map_data["radius"] = map_data["energy"].clip(lower=1, upper=100) * 2000 + 20000
                layer = pdk.Layer(
                    "ScatterplotLayer", map_data, get_position="[longitude, latitude]",
                    get_radius="radius", radius_min_pixels=4, radius_max_pixels=18,
                    get_fill_color=[249, 115, 22, 170], get_line_color=[100, 45, 12],
                    line_width_min_pixels=1, pickable=True,
                )
                deck = pdk.Deck(
                    layers=[layer],
                    initial_view_state=pdk.ViewState(latitude=0, longitude=0, zoom=1.1),
                    tooltip={"html": "<b>Date:</b> {date_label}<br/>"
                                     "<b>Radiated energy:</b> {energy_label} × 10¹⁰ J<br/>"
                                     "<b>Latitude:</b> {latitude}<br/><b>Longitude:</b> {longitude}",
                             "style": {"color": "white"}},
                    map_style=None,
                )
                st.pydeck_chart(deck, width="stretch")
                st.caption("Hover over a marker for the date, energy, and coordinates. Marker sizes reflect recorded radiated energy, capped for readability.")
                st.write("**Science takeaway:** A detection map shows *where records have coordinates*. It does not prove one hemisphere is more likely to experience fireballs.")
                with st.expander("Inspect exact event dates and coordinates"):
                    table = locations[["date", "energy", "latitude", "longitude"]].copy()
                    table.columns = ["Date (UTC)", "Radiated energy (× 10¹⁰ J)", "Latitude", "Longitude"]
                    st.dataframe(table.sort_values("Radiated energy (× 10¹⁰ J)", ascending=False),
                                 hide_index=True, width="stretch")
        else:
            st.caption("Make your prediction before revealing the map.")

    with tab3:
        show_mission_intro("Mission 3: Faster means more energetic?", "**Myth or fact:** Faster fireballs *always* release more radiated energy.")
        start, end = st.select_slider("Select the years to investigate", options=available_years,
                                      value=(available_years[0], available_years[-1]), key="m3_range")
        measurement = st.selectbox("Compare velocity with", list(MEASUREMENTS.keys()), key="m3_measure")
        info = MEASUREMENTS[measurement]
        st.caption(info["description"])
        myth_guess = st.radio("Your prediction", ["Fact: faster always means more energy", "Myth: speed alone doesn't settle it"], key="m3_guess")
        reveal3 = st.checkbox("Reveal Mission 3 evidence", key="m3_reveal")
        if reveal3:
            period = filter_fireballs(data, start_year=start, end_year=end)
            valid = period.dropna(subset=["vel", info["column"]])
            st.metric("Events with both plotted measurements", len(valid))
            if valid.empty:
                st.warning("There are no observations with both measurements in this period. Choose a wider year range.")
            else:
                x_label = "Velocity (km/s)"
                y_label = f"{measurement} ({info['unit']})"
                graph = pd.DataFrame({x_label: valid["vel"], y_label: valid[info["column"]]})
                st.subheader(f"Velocity vs. {measurement.lower()} ({start}–{end})")
                st.scatter_chart(graph, x=x_label, y=y_label, x_label=x_label,
                                 y_label=y_label, color="#0D9488", width="stretch")
                # The claim concerns radiated energy, regardless of which other
                # measurement the student chooses to explore in the scatter plot.
                pair = find_velocity_counterexample(period)
                if pair is not None:
                    slower, faster = pair
                    if myth_guess.startswith("Myth"):
                        st.success("Correct: the word 'always' makes this a myth for these recorded observations.")
                    else:
                        st.info("The data contain a counterexample, so 'always' is not supported.")
                    st.write(f"**Counterexample:** A slower event at **{slower.vel:.1f} km/s** radiated **{slower.energy:g} × 10¹⁰ J**, "
                             f"while a faster event at **{faster.vel:.1f} km/s** radiated only **{faster.energy:g} × 10¹⁰ J**.")
                else:
                    st.info("No counterexample was found in this selected period. This does not prove an 'always' claim.")
                st.write("**Science takeaway:** Speed isn't the only factor involved. Also, NASA's radiated-energy measurement is not identical to estimated total impact energy.")
                st.caption(f"{len(period) - len(valid)} observations in this range were excluded from the chart because velocity or the selected measurement was missing.")
        else:
            st.caption("Reveal the scatter plot and evidence after making your prediction.")

    st.divider()
    st.caption("About the data: Cosmic Clues uses NASA’s Fireballs dataset (nasa_fireballs.csv). Not every fireball is detected or recorded, and the most recent year may contain incomplete data.")


if __name__ == "__main__":
    main()
