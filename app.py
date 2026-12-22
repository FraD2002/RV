"""Two steps of Chapter 2 on local CSV observations."""

import streamlit as st

import data
import diagnostics


parse = st.cache_data(show_spinner=False)(data.parse_csv)


def selected_files():
    available = data.local_files()
    selected = [st.session_state.get(key) for key in ("file_x", "file_y")]
    missing = [name for name in selected if name and name not in available]
    if missing:
        st.warning("No longer available · " + ", ".join(missing))
        st.session_state.file_x = None
        st.session_state.file_y = None
    if not available:
        st.info("No CSV files in data/raw.")
        st.stop()
    with st.container(horizontal=True):
        first = choice("CSV file", available, "file_x", placeholder="Choose a local CSV",
                       on_change=st.session_state.pop, args=("file_y", None))
        if not first:
            if not on_data:
                st.info("Select a CSV on Data.")
            st.stop()
        others = [name for name in available if name != first]
        second = None
        if others:
            second = choice("Second CSV (optional)", others, "file_y", placeholder="Use only the first file",
                            help="With two files, the first supplies X and the second supplies Y.")
    files = []
    for name in (first, second):
        if not name:
            continue
        try:
            files.append(parse(data.read_local(name), name))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{name} · {exc}") from exc
    return files


def choice(label, options, key, **kwargs):
    if not on_data:
        return st.session_state.get(key)
    return st.selectbox(label, options, index=None, key=key, persist_state="session", **kwargs)


def select_series(side, file, date_formats, exclude=None):
    columns = {label: pos for pos, label in file.labels.items() if label != exclude}
    source = f"{file.name}:{file.digest}"
    with st.container(horizontal=True):
        if len(file.labels) == 1:
            selected = next(iter(columns))
            unit_label = f"Unit {side} · {selected}"
        else:
            selected = choice(f"Series {side} · {file.name}", list(columns), f"{side}:{source}:{exclude}",
                              placeholder="Optional" if exclude else "Choose a column")
            if not selected:
                if exclude:
                    return None
                if not on_data:
                    st.info(f"Select Series {side} on Data.")
                st.stop()
            unit_label = f"Unit {side}"
        pos = columns[selected]
        key = f"{side}:{source}:{pos}"
        unit = choice(unit_label, ["%", "bp", "decimal"], key + ":unit", width=220,
                      accept_new_options=True, placeholder="As quoted",
                      help="Optional for a single series. For rates use %, bp or decimal. Otherwise type the common unit.")

    settings = {}
    while True:
        try:
            return data.clean(file, pos, unit, **settings)
        except data.Ambiguous as exc:
            if exc.field == "date_format":
                if file.name not in date_formats:
                    date_key = f"{source}:date"
                    date_formats[file.name] = choice(f"{file.name} · {exc}", exc.options, date_key)
                value = date_formats[file.name]
            else:
                value = choice(f"Series {side} · {exc}", exc.options, key + ":decimal")
            if value is None:
                if not on_data:
                    st.info(f"Clarify the format of {file.name} on Data.")
                st.stop()
            settings[exc.field] = value


def select_dates(left, right):
    """Apply the same calendar bounds to both histories before aligning or differencing."""
    series = [left[0]] if right is None else [left[0], right[0]]
    first = min(s.index[0] for s in series).date()
    last = max(s.index[-1] for s in series).date()
    sources = [(s.attrs["source"], s.name) for s in series]
    key = f"dates:{sources}:{first}:{last}"
    if on_data:
        dates = st.date_input(
            "Date range (optional)", [], min_value=first, max_value=last, format="YYYY-MM-DD",
            key=key, persist_state="session", width=320, quick_select_options=False,
            help=f"Both dates are included. Clear the range to use the full history from {first} to {last}.",
        )
    else:
        dates = st.session_state.get(key, ())
    if not dates:
        return left, right
    if len(dates) < 2:
        st.info("Select an end date on Data or clear the range for the full history.")
        st.stop()

    def trim(item):
        values, note = item
        return data.date_span(values, *dates), f"Full CSV · {note}" if note else ""

    return trim(left), trim(right) if right is not None else None


def show_history(series, note=""):
    if series.empty:
        return
    st.subheader(series.name)
    if note:
        st.caption(note)
    if not series.attrs["frequency"] and len(series) > 1:
        gaps = series.index.to_series().diff().dt.days
        st.caption(f"Days between observations · Min {gaps.min():g}   Max {gaps.max():g}")
    for figure, line in diagnostics.history(series):
        st.echarts_chart(figure, height=315, theme=None, alt=figure["yAxis"]["name"] + " by date")
        st.text(line)


def show_diagnostics(series, paired):
    active = series.name if paired else f"{series.attrs['source']} · {series.name}"
    unit = series.attrs["unit"]
    levels = len(series)
    st.text(f"{active} ({unit}) · {series.index[0]:%Y-%m-%d} to {series.index[-1]:%Y-%m-%d} · "
            f"{levels:,} level{'s' if levels != 1 else ''} · {levels - 1:,} change{'s' if levels != 2 else ''}")
    count = st.number_input("Number of buckets", 1, 1000, 10, key="buckets", width=200, persist_state="session")
    table = diagnostics.buckets(series, count)
    for figure, caption in diagnostics.estimates(series, table, paired):
        st.echarts_chart(figure, height=360, theme=None, alt=figure["yAxis"]["name"] + " by starting level")
        st.caption(caption)
    counts = table["count"].rename("Observations").rename_axis(f"Bucket midpoint ({unit})")
    st.dataframe(counts.reset_index(), hide_index=True,
                 alt="Number of changes starting in each bucket, including empty buckets")


st.set_page_config(page_title="Chapter 2 · Data and diagnostics", layout="wide")
page = st.sidebar.radio("Chapter 2", ["Data", "Diagnostics for Model Selection"], key="page")
on_data = page == "Data"
with st.container(width=1050):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title(page if on_data else page.upper())
        if on_data:
            st.button("Refresh files", icon=":material/refresh:")
    try:
        files = selected_files()
        date_formats = {}
        left = select_series("X", files[0], date_formats)
        right = None
        if len(files) == 2:
            right = select_series("Y", files[1], date_formats)
        elif len(files[0].labels) > 1:
            right = select_series("Y", files[0], date_formats, exclude=left[0].name)
        left, right = select_dates(left, right)
        active = left[0]
        missing = [item[0].name for item in (left, right) if item is not None and item[0].empty]
        if missing:
            st.info(f"No observations for {' and '.join(missing)} in this date range.")
            active = None
        elif right is not None:
            try:
                active = data.spread(active, right[0])
            except ValueError as exc:
                st.warning(str(exc))
                active = None
        if on_data:
            show_history(*left)
            if right is not None:
                show_history(*right)
                if active is not None:
                    show_history(active)
        elif active is not None:
            show_diagnostics(active, right is not None)
    except (OSError, ValueError) as exc:
        st.error(str(exc))
