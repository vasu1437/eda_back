from __future__ import annotations

import io
import math
import os
from datetime import datetime, timezone
from html import escape
from typing import Any

import numpy as np
import pandas as pd
import reportlab
from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String, Wedge
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


_PALETTE = ("#7488FF", "#35C99A", "#FFB45C", "#E879F9", "#4BBBE8", "#FF7883", "#A3D66F", "#AD8CFF")
_INK = colors.HexColor("#263449")
_MUTED = colors.HexColor("#65748B")
_GRID = colors.HexColor("#E3E8F0")


def _register_fonts() -> tuple[str, str]:
    font_dir = os.path.join(os.path.dirname(reportlab.__file__), "fonts")
    regular_name, bold_name = "DataVisReport", "DataVisReport-Bold"
    registered = set(pdfmetrics.getRegisteredFontNames())
    if regular_name not in registered:
        pdfmetrics.registerFont(TTFont(regular_name, os.path.join(font_dir, "Vera.ttf")))
    if bold_name not in registered:
        pdfmetrics.registerFont(TTFont(bold_name, os.path.join(font_dir, "VeraBd.ttf")))
    return regular_name, bold_name


def _cell(value: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(str(value)).replace("\n", "<br/>"), style)


def _table(
    rows: list[list[Any]],
    widths: list[float],
    body_style: ParagraphStyle,
    header_style: ParagraphStyle,
) -> Table:
    data = [[_cell(value, header_style) for value in rows[0]]]
    data.extend([_cell(value, body_style) for value in row] for row in rows[1:])
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    commands: list[tuple[Any, ...]] = [
        ("BACKGROUND", (0, 0), (-1, 0), _INK),
        ("GRID", (0, 0), (-1, -1), 0.35, _GRID),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for row_index in range(2, len(rows), 2):
        commands.append(("BACKGROUND", (0, row_index), (-1, row_index), colors.HexColor("#F5F7FB")))
    table.setStyle(TableStyle(commands))
    return table


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _format_number(value: Any) -> str:
    number = _number(value)
    if number is None:
        return "—"
    return f"{number:,.4g}"


def _draw_text(
    drawing: Drawing,
    x: float,
    y: float,
    text: str,
    font: str,
    size: float = 7,
    color: colors.Color = _MUTED,
    anchor: str = "start",
    angle: float = 0,
) -> None:
    drawing.add(
        String(
            x,
            y,
            str(text),
            fontName=font,
            fontSize=size,
            fillColor=color,
            textAnchor=anchor,
            angle=angle,
        )
    )


def _axes(drawing: Drawing, x_name: str, y_name: str, low: float, high: float, font: str):
    left, right, bottom, top = 58, 488, 43, 183
    if high <= low:
        high = low + 1
    for tick in range(5):
        value = low + (high - low) * tick / 4
        y = bottom + (top - bottom) * tick / 4
        drawing.add(Line(left, y, right, y, strokeColor=_GRID, strokeWidth=0.6))
        _draw_text(drawing, left - 7, y - 2, _format_number(value), font, 6, anchor="end")
    drawing.add(Line(left, bottom, left, top, strokeColor=_MUTED, strokeWidth=0.8))
    drawing.add(Line(left, bottom, right, bottom, strokeColor=_MUTED, strokeWidth=0.8))
    _draw_text(drawing, (left + right) / 2, 5, x_name[:70], font, 7, anchor="middle", color=_INK)
    _draw_text(drawing, 10, (bottom + top) / 2, y_name[:50], font, 7, anchor="middle", color=_INK, angle=90)
    return left, right, bottom, top, low, high


def _chart_drawing(chart: dict[str, Any], font: str) -> Drawing:
    drawing = Drawing(500, 205)
    chart_type = chart.get("type", "")
    data = chart.get("data") or []

    if chart_type == "heatmap" and isinstance(data, dict):
        columns = list(data)[:8]
        if not columns:
            _draw_text(drawing, 250, 100, "No correlation values available", font, 10, anchor="middle")
            return drawing
        cell = min(25, 180 / len(columns))
        left, bottom = 145, 35
        for column_index, column in enumerate(columns):
            x = left + column_index * cell
            _draw_text(drawing, x + cell / 2, bottom + len(columns) * cell + 7, column[:12], font, 6,
                       anchor="middle", angle=45)
            for row_index, row in enumerate(columns):
                y = bottom + (len(columns) - row_index - 1) * cell
                value = _number(data.get(column, {}).get(row))
                if value is None:
                    fill = colors.HexColor("#EEF1F5")
                    label = "—"
                else:
                    strength = min(1, abs(value))
                    base = (53, 201, 154) if value >= 0 else (248, 112, 130)
                    shade = 1 - strength * 0.72
                    fill = colors.Color(*(component / 255 * (1 - shade) + shade for component in base))
                    label = f"{value:.1f}"
                drawing.add(Rect(x, y, cell, cell, fillColor=fill, strokeColor=colors.white, strokeWidth=0.5))
                _draw_text(drawing, x + cell / 2, y + cell / 2 - 2, label, font, 6, color=_INK, anchor="middle")
                if column_index == 0:
                    _draw_text(drawing, left - 5, y + cell / 2 - 2, row[:12], font, 6, anchor="end")
        if len(data) > len(columns):
            _draw_text(drawing, 145, 15, f"Showing {len(columns)} of {len(data)} numeric columns", font, 6)
        return drawing

    if chart_type in {"pie", "donut"}:
        slices = [(str(item.get("label", "")), _number(item.get("value")) or 0) for item in data]
        slices = [(label, value) for label, value in slices if value > 0]
        total = sum(value for _, value in slices)
        if not total:
            _draw_text(drawing, 250, 100, "No positive values to display", font, 10, anchor="middle")
            return drawing
        start = 0.0
        for index, (_, value) in enumerate(slices):
            end = start + 360 * value / total
            drawing.add(
                Wedge(
                    145,
                    106,
                    76,
                    start,
                    end,
                    fillColor=colors.HexColor(_PALETTE[index % len(_PALETTE)]),
                    strokeColor=colors.white,
                    strokeWidth=1,
                )
            )
            start = end
        if chart_type == "donut":
            drawing.add(Circle(145, 106, 39, fillColor=colors.white, strokeColor=colors.white))
        for index, (label, value) in enumerate(slices[:9]):
            y = 180 - index * 19
            drawing.add(Rect(260, y - 1, 9, 9, fillColor=colors.HexColor(_PALETTE[index % len(_PALETTE)]),
                             strokeColor=None))
            legend = f"{label[:32]}  {_format_number(value)} ({value / total:.1%})"
            _draw_text(drawing, 275, y, legend, font, 7)
        if len(slices) > 9:
            _draw_text(drawing, 275, 180 - 9 * 19, f"... and {len(slices) - 9} more", font, 7)
        return drawing

    if chart_type == "box":
        rows = [item for item in data if all(_number(item.get(key)) is not None
                                             for key in ("min", "q1", "median", "q3", "max"))][:10]
        if not rows:
            _draw_text(drawing, 250, 100, "No box plot statistics available", font, 10, anchor="middle")
            return drawing
        minimum = min(_number(row["min"]) for row in rows)
        maximum = max(_number(row["max"]) for row in rows)
        if minimum == maximum:
            maximum = minimum + 1
        left, right, top, row_gap = 105, 488, 180, 15
        for tick in range(5):
            value = minimum + (maximum - minimum) * tick / 4
            x = left + (right - left) * tick / 4
            drawing.add(Line(x, 30, x, top, strokeColor=_GRID, strokeWidth=0.5))
            _draw_text(drawing, x, 18, _format_number(value), font, 6, anchor="middle")
        for index, row in enumerate(rows):
            y = top - index * row_gap
            scale = lambda value: left + (float(value) - minimum) / (maximum - minimum) * (right - left)
            drawing.add(Line(scale(row["min"]), y, scale(row["max"]), y, strokeColor=_INK, strokeWidth=1))
            drawing.add(Rect(scale(row["q1"]), y - 4, max(1, scale(row["q3"]) - scale(row["q1"])), 8,
                             fillColor=colors.HexColor("#DCE3FF"), strokeColor=colors.HexColor(_PALETTE[0])))
            drawing.add(Line(scale(row["median"]), y - 5, scale(row["median"]), y + 5,
                             strokeColor=colors.HexColor(_PALETTE[0]), strokeWidth=1.5))
            _draw_text(drawing, left - 7, y - 2, str(row.get("label", ""))[:15], font, 6, anchor="end")
        _draw_text(drawing, (left + right) / 2, 3, str(chart.get("y", "Value"))[:60], font, 7, anchor="middle",
                   color=_INK)
        return drawing

    if chart_type == "scatter":
        points = [(x, y) for item in data
                  if (x := _number(item.get("x"))) is not None
                  and (y := _number(item.get("y"))) is not None][:1500]
        if not points:
            _draw_text(drawing, 250, 100, "No complete numeric pairs to display", font, 10, anchor="middle")
            return drawing
        x_values, y_values = zip(*points)
        x_low, x_high = min(x_values), max(x_values)
        y_low, y_high = min(y_values), max(y_values)
        if x_low == x_high:
            x_high = x_low + 1
        if y_low == y_high:
            y_high = y_low + 1
        left, right, bottom, top = 58, 488, 43, 183
        drawing.add(Line(left, bottom, left, top, strokeColor=_MUTED, strokeWidth=0.8))
        drawing.add(Line(left, bottom, right, bottom, strokeColor=_MUTED, strokeWidth=0.8))
        for x_value, y_value in points:
            x = left + (x_value - x_low) / (x_high - x_low) * (right - left)
            y = bottom + (y_value - y_low) / (y_high - y_low) * (top - bottom)
            drawing.add(Circle(x, y, 2, fillColor=colors.HexColor(_PALETTE[0]), strokeColor=None))
        _draw_text(drawing, (left + right) / 2, 5, str(chart.get("x", "X"))[:60], font, 7,
                   anchor="middle", color=_INK)
        _draw_text(drawing, 10, (bottom + top) / 2, str(chart.get("y", "Y"))[:45], font, 7,
                   anchor="middle", color=_INK, angle=90)
        _draw_text(drawing, left, bottom - 13, _format_number(x_low), font, 6)
        _draw_text(drawing, right, bottom - 13, _format_number(x_high), font, 6, anchor="end")
        _draw_text(drawing, left - 7, bottom, _format_number(y_low), font, 6, anchor="end")
        _draw_text(drawing, left - 7, top, _format_number(y_high), font, 6, anchor="end")
        return drawing

    points = [(str(item.get("label", "")), _number(item.get("value"))) for item in data]
    points = [(label, value) for label, value in points if value is not None][:12]
    if not points:
        _draw_text(drawing, 250, 100, "No values available to display", font, 10, anchor="middle")
        return drawing
    values = [value for _, value in points]
    low, high = min(0.0, min(values)), max(0.0, max(values))
    if low == high:
        high = low + 1
    left, right, bottom, top, low, high = _axes(
        drawing, str(chart.get("x", "Category")), str(chart.get("y", "Value")), low, high, font
    )
    baseline = bottom + (0 - low) / (high - low) * (top - bottom)
    centers = [left + (right - left) * (index + 0.5) / len(points) for index in range(len(points))]
    mapped = [bottom + (value - low) / (high - low) * (top - bottom) for value in values]
    if chart_type in {"line", "area"} and len(points) > 1:
        vertices: list[float] = [centers[0], baseline]
        for x, y in zip(centers, mapped):
            vertices.extend((x, y))
        vertices.extend((centers[-1], baseline))
        if chart_type == "area":
            drawing.add(Polygon(vertices, fillColor=colors.HexColor("#DCE3FF"),
                                strokeColor=colors.HexColor("#DCE3FF")))
        for index in range(len(points) - 1):
            drawing.add(Line(centers[index], mapped[index], centers[index + 1], mapped[index + 1],
                             strokeColor=colors.HexColor(_PALETTE[0]), strokeWidth=1.7))
        for x, y in zip(centers, mapped):
            drawing.add(Circle(x, y, 2.5, fillColor=colors.HexColor(_PALETTE[0]), strokeColor=None))
    else:
        width = min(30, (right - left) / len(points) * 0.64)
        for index, ((_, value), x, y) in enumerate(zip(points, centers, mapped)):
            color = colors.HexColor(_PALETTE[index % len(_PALETTE)])
            drawing.add(Rect(x - width / 2, min(y, baseline), width, max(0.7, abs(y - baseline)),
                             fillColor=color, strokeColor=None))
    for index, (label, _) in enumerate(points):
        _draw_text(drawing, centers[index], 27, label[:10], font, 6, anchor="middle")
    return drawing


def build_eda_pdf(
    df: pd.DataFrame,
    original_df: pd.DataFrame,
    filename: str,
    suggested_charts: list[dict[str, Any]],
    outlier_results: list[dict[str, Any]],
) -> io.BytesIO:
    regular_font, bold_font = _register_fonts()
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], fontName=bold_font, fontSize=22, leading=28,
        textColor=_INK, alignment=TA_LEFT, spaceAfter=5,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle", parent=styles["Normal"], fontName=regular_font, fontSize=9, leading=13,
        textColor=_MUTED, spaceAfter=14,
    )
    heading_style = ParagraphStyle(
        "ReportHeading", parent=styles["Heading2"], fontName=bold_font, fontSize=14, leading=18,
        textColor=_INK, spaceBefore=12, spaceAfter=7, keepWithNext=True,
    )
    subheading_style = ParagraphStyle(
        "ReportSubheading", parent=styles["Heading3"], fontName=bold_font, fontSize=10, leading=14,
        textColor=_INK, spaceBefore=8, spaceAfter=4, keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "ReportBody", parent=styles["BodyText"], fontName=regular_font, fontSize=7.5, leading=10,
        textColor=_INK, spaceAfter=5,
    )
    table_style = ParagraphStyle("ReportTableCell", parent=body_style, fontSize=6.5, leading=8)
    header_style = ParagraphStyle(
        "ReportTableHeader", parent=table_style, fontName=bold_font, textColor=colors.white,
    )
    page_width = A4[0] - 84

    def heading(text: str) -> Paragraph:
        return Paragraph(escape(text), heading_style)

    def page_chrome(canvas, document) -> None:
        canvas.saveState()
        canvas.setFont(regular_font, 7)
        canvas.setFillColor(_MUTED)
        canvas.drawString(42, 22, f"DataVisluation | {filename[:60]}")
        canvas.drawRightString(A4[0] - 42, 22, f"Page {document.page}")
        canvas.restoreState()

    output = io.BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=A4, rightMargin=42, leftMargin=42, topMargin=42, bottomMargin=38,
        title=f"EDA Report - {filename}", author="DataVisluation",
    )
    story: list[Any] = [
        Paragraph("Exploratory Data Analysis Report", title_style),
        Paragraph(
            f"Dataset: <b>{escape(filename)}</b> &nbsp; | &nbsp; "
            f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            subtitle_style,
        ),
    ]

    initial_missing = int(original_df.isna().sum().sum())
    current_missing = int(df.isna().sum().sum())
    initial_duplicates = int(original_df.duplicated().sum())
    current_duplicates = int(df.duplicated().sum())
    current_cell_count = max(1, len(df) * max(1, len(df.columns)))
    numeric_columns = list(df.select_dtypes(include=np.number).columns)
    categorical_columns = [
        column for column in df.columns
        if not pd.api.types.is_numeric_dtype(df[column])
        and not pd.api.types.is_datetime64_any_dtype(df[column])
    ]
    metrics = [
        ["Rows", "Columns", "Missing now", "Duplicates now"],
        [f"{len(df):,}", f"{len(df.columns):,}", f"{current_missing:,}", f"{current_duplicates:,}"],
        ["Numeric fields", "Categorical fields", "Missing on upload", "Duplicates on upload"],
        [f"{len(numeric_columns):,}", f"{len(categorical_columns):,}", f"{initial_missing:,}", f"{initial_duplicates:,}"],
    ]
    story.extend([
        _table(metrics, [page_width / 4] * 4, table_style, header_style),
        Spacer(1, 8),
        Paragraph(
            "Statistics and charts below use the current dataset. The upload-time missing and duplicate counts "
            "are included for comparison where available.",
            body_style,
        ),
        heading("Missing-value audit"),
    ])
    missing_rows: list[list[Any]] = [["Column", "Type", "Missing on upload", "Missing now", "Missing now %", "Unique now"]]
    for column in df.columns:
        original_missing = int(original_df[column].isna().sum()) if column in original_df else 0
        missing_now = int(df[column].isna().sum())
        missing_rows.append([
            column, str(df[column].dtype), f"{original_missing:,}", f"{missing_now:,}",
            f"{(missing_now / len(df) * 100) if len(df) else 0:.1f}%",
            f"{df[column].nunique(dropna=True):,}",
        ])
    story.append(_table(missing_rows, [115, 78, 83, 68, 80, 68], table_style, header_style))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f"Missing cells reduced by {max(0, initial_missing - current_missing):,} since upload. "
        f"Current missing rate: {(current_missing / current_cell_count * 100):.2f}%.",
        body_style,
    ))

    story.append(heading("Column profile"))
    profile_rows: list[list[Any]] = [["Column", "Data type", "Non-null", "Missing", "Missing %", "Unique", "Sample values"]]
    for column in df.columns:
        sample = " | ".join(str(value)[:28] for value in df[column].dropna().head(3).tolist()) or "—"
        missing = int(df[column].isna().sum())
        profile_rows.append([
            column, str(df[column].dtype), f"{df[column].notna().sum():,}", f"{missing:,}",
            f"{(missing / len(df) * 100) if len(df) else 0:.1f}%",
            f"{df[column].nunique(dropna=True):,}", sample,
        ])
    story.append(_table(profile_rows, [84, 70, 53, 48, 55, 48, page_width - 358],
                        table_style, header_style))

    story.append(heading("Numeric descriptive statistics"))
    if numeric_columns:
        stats_rows: list[list[Any]] = [["Column", "Count", "Mean", "Std dev", "Min", "Q1", "Median", "Q3", "Max"]]
        for column in numeric_columns:
            series = df[column].dropna()
            stats_rows.append([
                column, f"{len(series):,}", _format_number(series.mean()), _format_number(series.std()),
                _format_number(series.min()), _format_number(series.quantile(.25)),
                _format_number(series.median()), _format_number(series.quantile(.75)),
                _format_number(series.max()),
            ])
        widths = [105] + [(page_width - 105) / 8] * 8
        story.append(_table(stats_rows, widths, table_style, header_style))
    else:
        story.append(Paragraph("No numeric columns were detected.", body_style))

    story.append(heading("Categorical value summaries"))
    if categorical_columns:
        for column in categorical_columns:
            story.append(Paragraph(escape(str(column)), subheading_style))
            counts = df[column].astype("string").fillna("(Missing)").value_counts(dropna=False)
            value_rows: list[list[Any]] = [["Value", "Count", "Share"]]
            for label, count in counts.head(10).items():
                value_rows.append([
                    str(label)[:100], f"{int(count):,}", f"{(int(count) / len(df) * 100) if len(df) else 0:.1f}%",
                ])
            if len(counts) > 10:
                rest = int(counts.iloc[10:].sum())
                value_rows.append([f"Other ({len(counts) - 10} values)", f"{rest:,}",
                                   f"{(rest / len(df) * 100) if len(df) else 0:.1f}%"])
            story.append(_table(value_rows, [page_width - 120, 60, 60], table_style, header_style))
    else:
        story.append(Paragraph("No categorical columns were detected.", body_style))

    story.append(heading("Outlier analysis"))
    if outlier_results:
        outlier_rows: list[list[Any]] = [["Column", "Flagged values", "IQR lower fence", "IQR upper fence", "Method"]]
        for result in outlier_results:
            outlier_rows.append([
                result["column"], f"{result['count']:,}", _format_number(result.get("lower")),
                _format_number(result.get("upper")), "IQR and Z-score",
            ])
        story.append(_table(outlier_rows, [110, 82, 100, 100, page_width - 392], table_style, header_style))
        story.append(Paragraph("Outliers are flagged for review and are not removed automatically.", body_style))
    else:
        story.append(Paragraph("No numeric columns were available for outlier analysis.", body_style))

    story.append(PageBreak())
    story.append(heading(f"Suggested visualizations ({len(suggested_charts)})"))
    if suggested_charts:
        story.append(Paragraph("Each graph is generated from the current dataset and includes its plotted axes.", body_style))
        for chart in suggested_charts:
            story.append(Paragraph(escape(str(chart.get("title", "Chart"))), subheading_style))
            story.append(_chart_drawing(chart, regular_font))
            story.append(Spacer(1, 6))
    else:
        story.append(Paragraph("No compatible chart suggestions were found for this dataset.", body_style))

    document.build(story, onFirstPage=page_chrome, onLaterPages=page_chrome)
    output.seek(0)
    return output
