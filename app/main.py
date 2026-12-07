from __future__ import annotations

import io, os, time, uuid, threading
from typing import Any
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
MAX_WORKSPACE_MB = int(os.getenv("MAX_WORKSPACE_MB", "200"))
MAX_DATASETS = int(os.getenv("MAX_DATASETS_PER_WORKSPACE", "10"))
TTL = int(os.getenv("WORKSPACE_TTL_SECONDS", "180"))
ORIGINS = [x.strip() for x in os.getenv("FRONTEND_ORIGINS", "http://localhost:5173").split(",") if x.strip()]

# Process-local RAM only. No files or database are used for dataset persistence.
workspaces: dict[str, dict[str, Any]] = {}
lock = threading.RLock()

def now(): return time.time()

def cleanup_expired():
    cutoff = now() - TTL
    with lock:
        expired = [k for k, v in workspaces.items() if v["last_seen"] < cutoff]
        for k in expired:
            workspaces.pop(k, None)

def get_ws(token: str | None):
    if not token or len(token) > 128:
        raise HTTPException(401, "Workspace token is missing or invalid.")
    cleanup_expired()
    with lock:
        ws = workspaces.get(token)
        if not ws:
            raise HTTPException(410, "Workspace expired. Create a new workspace and upload again.")
        ws["last_seen"] = now()
        return ws

def dataset_id_from(ws, dataset_id):
    if dataset_id not in ws["datasets"]:
        raise HTTPException(404, "Dataset not found in this workspace.")
    return ws["datasets"][dataset_id]["df"]

def frame_bytes(df):
    return int(df.memory_usage(index=True, deep=True).sum())

def total_bytes(ws):
    return sum(frame_bytes(d["df"]) + frame_bytes(d["original"]) for d in ws["datasets"].values())

def serial(v):
    if pd.isna(v): return None
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return float(v)
    if isinstance(v, (np.bool_,)): return bool(v)
    if isinstance(v, (pd.Timestamp,)): return v.isoformat()
    return v.item() if isinstance(v, np.generic) else v

def records(df, limit=100):
    view = df.head(limit).copy()
    return [{str(k): serial(v) for k, v in row.items()} for row in view.to_dict(orient="records")]

def profile_df(df):
    out = []
    for col in df.columns:
        s = df[col]
        out.append({
            "column": str(col), "dtype": str(s.dtype), "missing": int(s.isna().sum()),
            "missing_pct": round(float(s.isna().mean()*100), 2),
            "unique": int(s.nunique(dropna=True)),
            "sample": [serial(x) for x in s.dropna().head(3).tolist()]
        })
    return out

def overview(df):
    numeric = df.select_dtypes(include=np.number)
    return {
        "rows": int(len(df)), "columns": int(len(df.columns)),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_bytes": frame_bytes(df),
        "numeric_columns": [str(x) for x in numeric.columns],
        "categorical_columns": [str(x) for x in df.select_dtypes(exclude=np.number).columns],
        "profile": profile_df(df),
        "describe": numeric.describe().replace({np.nan: None}).to_dict() if len(numeric.columns) else {}
    }

def safe_json(value):
    if isinstance(value, dict): return {str(k): safe_json(v) for k,v in value.items()}
    if isinstance(value, list): return [safe_json(v) for v in value]
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return None if np.isnan(value) else float(value)
    if isinstance(value, (np.bool_,)): return bool(value)
    if pd.isna(value): return None
    return value

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    with lock: workspaces.clear()

app = FastAPI(title="DataVisluation API", version="2.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])

def token_header(x_workspace_token: str | None = Header(default=None)):
    return x_workspace_token

class CleanRequest(BaseModel):
    dataset_id: str
    missing: dict[str, str] = Field(default_factory=dict)
    duplicates: str = "keep"  # keep | all | selected
    duplicate_columns: list[str] = Field(default_factory=list)
    custom_values: dict[str, Any] = Field(default_factory=dict)

class CustomChartRequest(BaseModel):
    dataset_id: str
    chart_type: str = "bar"
    x: str
    y: str | None = None
    aggregation: str = "mean"
    top_n: int = 30
    bins: int = Field(default=20, ge=5, le=100)

class DeleteRequest(BaseModel):
    dataset_id: str

@app.get("/health")
def health():
    cleanup_expired()
    return {"status": "ok", "service": "datavisluation-api"}

@app.post("/api/session")
def create_session(x_workspace_token: str | None = Header(default=None)):
    cleanup_expired()
    with lock:
        if x_workspace_token and x_workspace_token in workspaces:
            workspaces[x_workspace_token]["last_seen"] = now()
            return {"workspace_id": x_workspace_token, "resumed": True, "ttl_seconds": TTL}
        token = uuid.uuid4().hex + uuid.uuid4().hex
        workspaces[token] = {"last_seen": now(), "datasets": {}}
        return {"workspace_id": token, "resumed": False, "ttl_seconds": TTL}

@app.post("/api/heartbeat")
def heartbeat(token: str = Header(alias="X-Workspace-Token")):
    get_ws(token)
    return {"ok": True, "ttl_seconds": TTL}

@app.post("/api/quit")
def quit_workspace(token: str = Header(alias="X-Workspace-Token")):
    with lock: workspaces.pop(token, None)
    return {"deleted": True}

@app.post("/api/upload")
async def upload(file: UploadFile = File(...), token: str = Header(alias="X-Workspace-Token"), sheet_name: str | None = None):
    ws = get_ws(token)
    name = file.filename or "dataset"
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if ext not in {"csv", "xlsx", "xls", "xlsm"}:
        raise HTTPException(400, "Only CSV, XLSX, XLS and XLSM files are supported.")
    content = await file.read((MAX_UPLOAD_MB * 1024 * 1024) + 1)
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {MAX_UPLOAD_MB} MB.")
    try:
        if ext == "csv":
            df = None
            for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
                try: df = pd.read_csv(io.BytesIO(content), encoding=enc); break
                except UnicodeDecodeError: continue
            if df is None: raise ValueError("Could not decode CSV.")
            sheets = []
        else:
            book = pd.ExcelFile(io.BytesIO(content))
            sheets = book.sheet_names
            chosen = sheet_name if sheet_name else sheets[0]
            if chosen not in sheets: raise ValueError("Selected Excel sheet does not exist.")
            df = pd.read_excel(io.BytesIO(content), sheet_name=chosen)
    except Exception as e:
        raise HTTPException(400, f"Could not read file: {e}")
    if df.empty or len(df.columns) == 0:
        raise HTTPException(400, "The selected file or sheet is empty.")
    df.columns = [str(c) for c in df.columns]
    if df.columns.duplicated().any():
        df.columns = [f"{c}_{i}" if df.columns[:i].tolist().count(c) else c for i,c in enumerate(df.columns)]
    if len(ws["datasets"]) >= MAX_DATASETS:
        raise HTTPException(413, f"Maximum {MAX_DATASETS} datasets per workspace.")
    did = uuid.uuid4().hex
    ws["datasets"][did] = {"name": name, "df": df.copy(deep=True), "original": df.copy(deep=True),
                           "history": [], "sheet": sheet_name, "created": now()}
    if total_bytes(ws) > MAX_WORKSPACE_MB * 1024 * 1024:
        ws["datasets"].pop(did, None)
        raise HTTPException(413, f"Workspace memory limit is {MAX_WORKSPACE_MB} MB.")
    return {"dataset_id": did, "filename": name, "rows": len(df), "columns": len(df.columns),
            "sheets": sheets, "selected_sheet": sheet_name or (sheets[0] if sheets else None),
            "preview": records(df), "overview": overview(df)}

@app.get("/api/datasets")
def list_datasets(token: str = Header(alias="X-Workspace-Token")):
    ws = get_ws(token)
    return [{"dataset_id": k, "filename": v["name"], "rows": len(v["df"]), "columns": len(v["df"].columns)}
            for k,v in ws["datasets"].items()]

@app.delete("/api/datasets/{dataset_id}")
def delete_dataset(dataset_id: str, token: str = Header(alias="X-Workspace-Token")):
    ws = get_ws(token)
    if dataset_id not in ws["datasets"]: raise HTTPException(404, "Dataset not found.")
    del ws["datasets"][dataset_id]
    return {"deleted": True}

@app.delete("/api/datasets")
def delete_all(token: str = Header(alias="X-Workspace-Token")):
    ws = get_ws(token); ws["datasets"].clear()
    return {"deleted_all": True}

@app.get("/api/preview")
def preview(dataset_id: str, token: str = Header(alias="X-Workspace-Token"),
            page: int = 1, page_size: int = Query(50, ge=1, le=500),
            search: str | None = None, sort_by: str | None = None, descending: bool = False):
    df = dataset_id_from(get_ws(token), dataset_id)
    filtered = df
    if search:
        mask = filtered.astype(str).apply(lambda c: c.str.contains(search, case=False, na=False)).any(axis=1)
        filtered = filtered[mask]
    if sort_by:
        if sort_by not in filtered.columns: raise HTTPException(400, "Unknown sort column.")
        filtered = filtered.sort_values(sort_by, ascending=not descending, na_position="last")
    total = len(filtered); start = max(0, page-1)*page_size
    return {"columns": list(df.columns), "rows": records(filtered.iloc[start:start+page_size], page_size),
            "total": total, "page": page, "page_size": page_size}

@app.get("/api/eda")
def eda(dataset_id: str, token: str = Header(alias="X-Workspace-Token")):
    return overview(dataset_id_from(get_ws(token), dataset_id))

@app.get("/api/profile")
def profile(dataset_id: str, token: str = Header(alias="X-Workspace-Token")):
    df = dataset_id_from(get_ws(token), dataset_id)
    return {"profile": profile_df(df)}

@app.post("/api/clean")
def clean(req: CleanRequest, token: str = Header(alias="X-Workspace-Token")):
    ws = get_ws(token)
    if req.dataset_id not in ws["datasets"]:
        raise HTTPException(404, "Dataset not found.")
    item = ws["datasets"][req.dataset_id]
    df = item["df"].copy(deep=True)
    item["history"].append(item["df"].copy(deep=True))
    for col, method in req.missing.items():
        if col not in df.columns: continue
        if method == "drop": df = df.dropna(subset=[col])
        elif method == "mean":
            if pd.api.types.is_numeric_dtype(df[col]): df[col] = df[col].fillna(df[col].mean())
        elif method == "median":
            if pd.api.types.is_numeric_dtype(df[col]): df[col] = df[col].fillna(df[col].median())
        elif method == "mode":
            modes = df[col].mode(dropna=True)
            if not modes.empty: df[col] = df[col].fillna(modes.iloc[0])
        elif method == "custom": df[col] = df[col].fillna(req.custom_values.get(col, ""))
    if req.duplicates == "all": df = df.drop_duplicates()
    elif req.duplicates == "selected":
        cols = [c for c in req.duplicate_columns if c in df.columns]
        if cols: df = df.drop_duplicates(subset=cols)
    item["df"] = df
    return {"overview": overview(df), "rows_removed": int(item["history"][-1].shape[0] - df.shape[0]),
            "preview": records(df)}

@app.post("/api/clean/undo")
def undo(req: DeleteRequest, token: str = Header(alias="X-Workspace-Token")):
    ws = get_ws(token)
    if req.dataset_id not in ws["datasets"]:
        raise HTTPException(404, "Dataset not found.")
    item = ws["datasets"][req.dataset_id]
    if not item["history"]: raise HTTPException(400, "Nothing to undo.")
    item["df"] = item["history"].pop()
    return {"overview": overview(item["df"]), "preview": records(item["df"])}

@app.get("/api/outliers")
def outliers(dataset_id: str, token: str = Header(alias="X-Workspace-Token"), method: str = "both"):
    df = dataset_id_from(get_ws(token), dataset_id)
    result = []
    for col in df.select_dtypes(include=np.number).columns:
        s = df[col].dropna()
        if s.empty: continue
        entry = {"column": str(col), "count": 0, "method": method, "lower": None, "upper": None, "indices": []}
        mask = pd.Series(False, index=s.index)
        if method in ("both", "iqr"):
            q1, q3 = s.quantile(.25), s.quantile(.75); iqr = q3-q1
            lo, hi = q1-1.5*iqr, q3+1.5*iqr
            mask |= (s < lo) | (s > hi); entry.update({"lower": float(lo), "upper": float(hi)})
        if method in ("both", "zscore"):
            std = s.std()
            if std and not np.isnan(std): mask |= ((s-s.mean()).abs()/std) > 3
        entry["count"] = int(mask.sum()); entry["indices"] = [int(i) for i in s[mask].index[:100]]
        result.append(entry)
    return {"method": method, "results": result}

@app.get("/api/charts")
def charts(dataset_id: str, token: str = Header(alias="X-Workspace-Token")):
    df = dataset_id_from(get_ws(token), dataset_id)
    suggestions = []
    numeric = list(df.select_dtypes(include=np.number).columns)
    date_columns = list(df.select_dtypes(include=["datetime", "datetimetz"]).columns)
    other_columns = list(df.select_dtypes(exclude=np.number).columns)
    for column in other_columns[:10]:
        sample = df[column].dropna().astype(str).head(1000)
        if len(sample) < 2:
            continue
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if parsed.notna().mean() >= .8 and parsed.nunique() > 1:
            date_columns.append(column)
    categorical = [column for column in other_columns if column not in date_columns]
    for i, c in enumerate(categorical[:3]):
        counts = df[c].fillna("Missing").astype(str).value_counts().head(12)
        data = [{"label": str(k), "value": int(v)} for k, v in counts.items()]
        unique = int(df[c].nunique(dropna=True))
        if i == 0 or unique > 6:
            suggestions.append({"title": f"Records by {c}", "type": "bar", "x": str(c), "y": "Record count",
                                "data": data})
        if unique > 1:
            pie_counts = df[c].fillna("Missing").astype(str).value_counts()
            pie_data = [{"label": str(k), "value": int(v)} for k, v in pie_counts.head(8).items()]
            if len(pie_counts) > 8:
                pie_data.append({"label": "Other", "value": int(pie_counts.iloc[8:].sum())})
            for chart_type, title in (("pie", f"{c} share"), ("donut", f"{c} share (donut)")):
                suggestions.append({"title": title, "type": chart_type, "x": str(c), "y": "Record count",
                                    "data": pie_data})
    for c in numeric[:3]:
        vals = df[c].dropna()
        if len(vals):
            counts, edges = np.histogram(vals, bins=min(12, max(5, int(np.sqrt(len(vals))))))
            suggestions.append({"title": f"Distribution of {c}", "type": "histogram", "x": str(c), "y": "Frequency",
                                "data": [{"label": f"{edges[i]:.3g}–{edges[i+1]:.3g}", "value": int(counts[i])}
                                         for i in range(len(counts))]})
    if categorical and numeric:
        category, value = categorical[0], numeric[0]
        grouped = df.groupby(category, dropna=False)[value].mean().dropna().sort_values(ascending=False).head(12)
        if len(grouped):
            grouped_data = [{"label": "Missing" if pd.isna(k) else str(k), "value": float(v)}
                            for k, v in grouped.items()]
            suggestions.append({
                "title": f"Average {value} by {category}", "type": "bar",
                "x": str(category), "y": f"Mean {value}",
                "data": grouped_data
            })
            suggestions.append({
                "title": f"{value} pattern across {category}", "type": "line",
                "x": str(category), "y": f"Mean {value}", "data": grouped_data
            })
            suggestions.append({
                "title": f"{value} magnitude across {category}", "type": "area",
                "x": str(category), "y": f"Mean {value}", "data": grouped_data
            })
        if int(df[category].nunique(dropna=False)) > 1:
            box_data = []
            for label, values in df.groupby(category, dropna=False)[value]:
                values = values.dropna()
                if values.empty:
                    continue
                box_data.append({
                    "label": "Missing" if pd.isna(label) else str(label),
                    "min": float(values.min()), "q1": float(values.quantile(.25)),
                    "median": float(values.median()), "q3": float(values.quantile(.75)),
                    "max": float(values.max())
                })
            if box_data:
                suggestions.append({"title": f"{value} spread by {category}", "type": "box",
                                    "x": str(category), "y": str(value), "data": box_data[:12]})
    if len(numeric) >= 2:
        points = df[numeric[:2]].dropna().head(2000)
        if len(points):
            x, y = numeric[:2]
            suggestions.append({"title": f"{y} vs {x}", "type": "scatter", "x": str(x), "y": str(y),
                                "data": [{"x": serial(a), "y": serial(b)}
                                         for a, b in points.itertuples(index=False, name=None)]})
        corr = df[numeric].corr().replace({np.nan: None}).to_dict()
        suggestions.append({"title": "Correlation matrix", "type": "heatmap",
                            "x": "Numeric columns", "y": "Correlation", "data": safe_json(corr)})
    if date_columns and numeric:
        date_col, value = date_columns[0], numeric[0]
        dates = pd.to_datetime(df[date_col], errors="coerce", format="mixed")
        timeline = pd.DataFrame({"date": dates, "value": df[value]}).dropna()
        trend = timeline.groupby("date")["value"].mean().sort_index().head(100)
        if len(trend) > 1:
            data = [{"label": str(k), "value": float(v)} for k, v in trend.items()]
            suggestions.append({"title": f"{value} over time", "type": "line",
                                "x": str(date_col), "y": str(value), "data": data})
            suggestions.append({"title": f"{value} trend volume", "type": "area",
                                "x": str(date_col), "y": str(value), "data": data})
    return {"charts": suggestions}

@app.post("/api/charts/custom")
def custom_chart(req: CustomChartRequest, token: str = Header(alias="X-Workspace-Token")):
    df = dataset_id_from(get_ws(token), req.dataset_id)
    chart_types = {"bar", "line", "area", "pie", "donut", "histogram", "scatter", "box", "heatmap"}
    if req.chart_type not in chart_types:
        raise HTTPException(400, "Unsupported chart type.")
    if req.chart_type != "heatmap" and req.x not in df.columns:
        raise HTTPException(400, "Selected chart column does not exist.")
    if req.y and req.y not in df.columns:
        raise HTTPException(400, "Selected chart column does not exist.")

    if req.chart_type == "histogram":
        if not pd.api.types.is_numeric_dtype(df[req.x]):
            raise HTTPException(400, "Histogram requires a numeric column.")
        vals = df[req.x].dropna()
        if vals.empty:
            raise HTTPException(400, "Histogram requires at least one non-empty value.")
        counts, edges = np.histogram(vals, bins=req.bins)
        data = [{"label": f"{edges[i]:.3g}–{edges[i+1]:.3g}", "value": int(counts[i])} for i in range(len(counts))]
    elif req.chart_type in {"pie", "donut"} and not req.y:
        data = [{"label": str(k), "value": int(v)} for k, v in
                df[req.x].fillna("Missing").astype(str).value_counts().head(req.top_n).items()]
    elif req.chart_type == "scatter":
        if not req.y:
            raise HTTPException(400, "Scatter plots require numeric X and Y columns.")
        if not pd.api.types.is_numeric_dtype(df[req.x]) or not pd.api.types.is_numeric_dtype(df[req.y]):
            raise HTTPException(400, "Scatter plots require numeric X and Y columns.")
        points = df[[req.x, req.y]].dropna().head(2000)
        if points.empty:
            raise HTTPException(400, "Scatter plot requires at least one complete X/Y pair.")
        data = [{"x": serial(x), "y": serial(y)} for x, y in points.itertuples(index=False, name=None)]
    elif req.chart_type == "box":
        if not req.y:
            raise HTTPException(400, "Box plots require a numeric Y column.")
        if not pd.api.types.is_numeric_dtype(df[req.y]):
            raise HTTPException(400, "Box plots require a numeric Y column.")
        grouped = df.groupby(req.x, dropna=False)[req.y]
        data = []
        for label, values in grouped:
            values = values.dropna()
            if values.empty:
                continue
            data.append({
                "label": "Missing" if pd.isna(label) else str(label),
                "min": float(values.min()),
                "q1": float(values.quantile(.25)),
                "median": float(values.median()),
                "q3": float(values.quantile(.75)),
                "max": float(values.max()),
            })
        data = data[:req.top_n]
        if not data:
            raise HTTPException(400, "Box plot requires at least one complete group.")
    elif req.chart_type == "heatmap":
        numeric = df.select_dtypes(include=np.number)
        if len(numeric.columns) < 2:
            raise HTTPException(400, "Correlation heatmaps require at least two numeric columns.")
        data = safe_json(numeric.corr().to_dict())
    elif not req.y:
        data = [{"label": str(k), "value": int(v)} for k, v in
                df[req.x].fillna("Missing").astype(str).value_counts().head(req.top_n).items()]
    else:
        if not pd.api.types.is_numeric_dtype(df[req.y]) and req.aggregation != "count":
            raise HTTPException(400, "Choose a numeric Y column for this aggregation.")
        grouped = df.groupby(req.x, dropna=False)[req.y]
        agg = req.aggregation if req.aggregation in {"mean", "sum", "min", "max", "count", "median"} else "mean"
        series = getattr(grouped, agg)().head(req.top_n)
        data = [{"label": "Missing" if pd.isna(k) else str(k), "value": serial(v)} for k, v in series.items()]
        if req.chart_type in {"bar", "pie", "donut"}:
            data.sort(key=lambda point: point["value"] or 0, reverse=True)
    if req.chart_type == "heatmap":
        title = "Correlation heatmap"
    elif req.chart_type == "scatter":
        title = f"Scatter — {req.x} vs {req.y}"
    elif req.chart_type == "box":
        title = f"Box plot — {req.y} by {req.x}"
    else:
        title = f"{req.chart_type.title()} — {req.x}"
    return {"title": title, "type": req.chart_type, "x": req.x,
            "y": req.y or "Record count", "data": data}

@app.get("/api/export/csv")
def export_csv(dataset_id: str, token: str = Header(alias="X-Workspace-Token")):
    df = dataset_id_from(get_ws(token), dataset_id)
    return StreamingResponse(io.BytesIO(df.to_csv(index=False).encode("utf-8-sig")),
        media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="cleaned_dataset.csv"'})

@app.get("/api/export/excel")
def export_excel(dataset_id: str, token: str = Header(alias="X-Workspace-Token")):
    df = dataset_id_from(get_ws(token), dataset_id); buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer: df.to_excel(writer, index=False, sheet_name="Cleaned Data")
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="cleaned_dataset.xlsx"'})

@app.get("/api/report/pdf")
def report_pdf(dataset_id: str, token: str = Header(alias="X-Workspace-Token")):
    from .pdf_report import build_eda_pdf

    ws = get_ws(token)
    df = dataset_id_from(ws, dataset_id)
    dataset = ws["datasets"][dataset_id]
    output = build_eda_pdf(
        df=df,
        original_df=dataset["original"],
        filename=dataset["name"],
        suggested_charts=charts(dataset_id, token)["charts"],
        outlier_results=outliers(dataset_id, token)["results"],
    )
    return StreamingResponse(output, media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="eda_report.pdf"'})
