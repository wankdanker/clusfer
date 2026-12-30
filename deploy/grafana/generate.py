#!/usr/bin/env python3
"""Writes the clusfer Grafana dashboard: python3 deploy/grafana/generate.py deploy/grafana/clusfer.json"""
import json, sys
DS = {"type": "prometheus", "uid": "${datasource}"}
panels, pid, y = [], [0], [0]

def nid():
    pid[0] += 1
    return pid[0]

def row(title):
    panels.append({"type": "row", "title": title, "id": nid(), "collapsed": False,
                   "gridPos": {"h": 1, "w": 24, "x": 0, "y": y[0]}, "panels": []})
    y[0] += 1

def place(w, h, x):
    return {"h": h, "w": w, "x": x, "y": y[0]}

def t(expr, legend="", instant=False, fmt=None):
    d = {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": chr(65 + len(cur))}
    if instant: d["instant"] = True; d["range"] = False
    if fmt: d["format"] = fmt
    cur.append(d)
    return d

cur = []
def stat(title, exprs, x, w=4, h=4, unit="short", desc="", thresholds=None, decimals=None, color="value"):
    global cur; cur = []
    for e, l in exprs: t(e, l)
    p = {"type": "stat", "title": title, "id": nid(), "datasource": DS, "description": desc,
         "gridPos": place(w, h, x), "targets": cur,
         "fieldConfig": {"defaults": {"unit": unit, "color": {"mode": "thresholds"},
             "thresholds": {"mode": "absolute", "steps": thresholds or [{"color": "green", "value": None}]}},
             "overrides": []},
         "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                     "colorMode": color, "graphMode": "area", "justifyMode": "auto", "textMode": "auto"}}
    if decimals is not None: p["fieldConfig"]["defaults"]["decimals"] = decimals
    panels.append(p)

def ts(title, exprs, x, w=12, h=8, unit="short", desc="", stack=False, overrides=None, fill=10, minv=0, maxv=None, draw="line"):
    global cur; cur = []
    for e, l in exprs: t(e, l)
    custom = {"drawStyle": draw, "lineWidth": 1, "fillOpacity": fill, "showPoints": "never",
              "spanNulls": False, "stacking": {"mode": "normal" if stack else "none", "group": "A"}}
    d = {"unit": unit, "custom": custom, "color": {"mode": "palette-classic"}}
    if minv is not None: d["min"] = minv
    if maxv is not None: d["max"] = maxv
    panels.append({"type": "timeseries", "title": title, "id": nid(), "datasource": DS, "description": desc,
                   "gridPos": place(w, h, x), "targets": cur,
                   "fieldConfig": {"defaults": d, "overrides": overrides or []},
                   "options": {"legend": {"displayMode": "table", "placement": "bottom", "calcs": ["mean", "max", "lastNotNull"]},
                               "tooltip": {"mode": "multi", "sort": "desc"}}})

def color(name, c):
    return {"matcher": {"id": "byName", "options": name}, "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": c}}]}
def regex_color(rx, c):
    return {"matcher": {"id": "byRegexp", "options": rx}, "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": c}}]}

M = 'model=~"$model"'
K = 'key=~"$key"'
MK = f'{M},{K}'
I = 'instance=~"$instance"'

# ---- Overview
row("Overview")
stat("Requests / s", [(f'sum(rate(clusfer_requests_total{{{MK}}}[$__rate_interval]))', "")], 0, unit="reqps", decimals=2)
stat("Errors (5xx)", [(f'(sum(rate(clusfer_requests_total{{{MK},status=~"5.."}}[$__rate_interval])) or vector(0)) / sum(rate(clusfer_requests_total{{{MK}}}[$__rate_interval]))', "")], 4,
     unit="percentunit", decimals=1, desc="Share of requests answered 5xx (including 502 after retries and 504 deadlines).",
     thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 0.01}, {"color": "red", "value": 0.05}])
stat("p95 latency", [(f'histogram_quantile(0.95, sum by (le) (rate(clusfer_request_duration_seconds_bucket{{{M}}}[$__rate_interval])))', "")], 8,
     unit="s", decimals=1, desc="Receiving a request to its answer (a stream's end).")
stat("In flight", [(f'sum(clusfer_requests_in_flight{{{M}}})', "")], 12, desc="Requests the gateways are answering now.")
stat("Queue waiting", [(f'sum(clusfer_queue_waiting{{{M}}})', "")], 16,
     desc="Jobs no worker has taken yet. The gateway reports per model; with several gateways, each reports the same queue.",
     thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 10}, {"color": "red", "value": 50}])
stat("Healthy instances", [(f'sum(clusfer_model_healthy_instances{{{M}}})', "healthy"), (f'sum(clusfer_model_instances{{{M}}})', "registered")], 20,
     desc="Instances passing their health check / registered, from the registry.", color="none")
y[0] += 4
stat("Tokens / s", [(f'sum(rate(clusfer_tokens_total{{{MK}}}[$__rate_interval]))', "")], 0, unit="short", decimals=0,
     desc="Prompt and completion tokens, from the usage in replies.")
stat("Completion tokens / s", [(f'sum(rate(clusfer_tokens_total{{{MK},kind="completion"}}[$__rate_interval]))', "")], 4, decimals=0)
stat("Oldest waiting job", [(f'max(clusfer_queue_oldest_seconds{{{M}}})', "")], 8, unit="s", decimals=1,
     desc="Age of the oldest job not yet taken. Overflow instances take jobs once this passes their overflow-after.",
     thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 10}, {"color": "red", "value": 60}])
stat("Slot use", [(f'sum(clusfer_worker_jobs_in_flight{{{I}}}) / sum(clusfer_worker_slots{{{I}}})', "")], 12, unit="percentunit", decimals=0,
     desc="Jobs running / slots, across the selected worker instances (needs worker metrics).",
     thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 0.8}, {"color": "red", "value": 0.95}])
stat("Handed off / s", [(f'sum(rate(clusfer_worker_jobs_total{{{I},result="handed_off"}}[$__rate_interval])) or vector(0)', "")], 16, unit="reqps", decimals=2,
     desc="Jobs a token-budgeted instance could not fit and passed to the overflow tier.")
stat("Engine restarts (range)", [(f'sum(increase(clusfer_worker_engine_restarts_total{{{I}}}[$__range])) or vector(0)', "")], 20, decimals=0,
     thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 1}, {"color": "red", "value": 5}])
y[0] += 4

# ---- Gateway
row("Requests (gateway)")
ts("Requests / s by model", [(f'sum by (model) (rate(clusfer_requests_total{{{MK}}}[$__rate_interval]))', "{{model}}")], 0, unit="reqps")
ts("Requests / s by status", [(f'sum by (status) (rate(clusfer_requests_total{{{MK}}}[$__rate_interval]))', "{{status}}")], 12, unit="reqps", stack=True,
   overrides=[regex_color("2..", "green"), regex_color("4..", "orange"), regex_color("429", "yellow"), regex_color("5..", "red")])
y[0] += 8
ts("Latency by model (p50 / p95 / p99)", [
    (f'histogram_quantile(0.50, sum by (le, model) (rate(clusfer_request_duration_seconds_bucket{{{M}}}[$__rate_interval])))', "p50 {{model}}"),
    (f'histogram_quantile(0.95, sum by (le, model) (rate(clusfer_request_duration_seconds_bucket{{{M}}}[$__rate_interval])))', "p95 {{model}}"),
    (f'histogram_quantile(0.99, sum by (le, model) (rate(clusfer_request_duration_seconds_bucket{{{M}}}[$__rate_interval])))', "p99 {{model}}")],
   0, unit="s", fill=0)
ts("Average time per request by model", [
    (f'sum by (model) (rate(clusfer_request_seconds_total{{{MK}}}[$__rate_interval])) / sum by (model) (rate(clusfer_requests_total{{{MK}}}[$__rate_interval]))', "{{model}}")],
   12, unit="s", fill=0, desc="From the per-key totals, so it follows the key filter.")
y[0] += 8
ts("Tokens / s by model", [
    (f'sum by (model) (rate(clusfer_tokens_total{{{MK},kind="prompt"}}[$__rate_interval]))', "prompt {{model}}"),
    (f'sum by (model) (rate(clusfer_tokens_total{{{MK},kind="completion"}}[$__rate_interval]))', "completion {{model}}")], 0)
ts("Tokens / s by key", [(f'sum by (key) (rate(clusfer_tokens_total{{{MK}}}[$__rate_interval]))', "{{key}}")], 12, stack=True,
   desc="Who is using the cluster: API key ids (or JWT subjects).")
y[0] += 8
ts("In flight by model", [(f'sum by (model) (clusfer_requests_in_flight{{{M}}})', "{{model}}")], 0, stack=True)
ts("Session affinity", [(f'sum by (placement) (rate(clusfer_affinity_total{{{M}}}[$__rate_interval]))', "{{placement}}")], 12, unit="reqps", stack=True,
   desc="pinned: went to the instance that served the conversation; moved: that instance did not take it in time; new: first of a conversation; none: no affinity.",
   overrides=[color("pinned", "green"), color("moved", "orange"), color("new", "blue"), color("none", "text")])
y[0] += 8

# ---- Queue
row("Queue and capacity")
ts("Queue by model", [
    (f'max by (model) (clusfer_queue_waiting{{{M}}})', "waiting {{model}}"),
    (f'max by (model) (clusfer_queue_running{{{M}}})', "running {{model}}")], 0,
   desc="max across gateways: each reports the same stream.")
ts("Oldest waiting job by model", [(f'max by (model) (clusfer_queue_oldest_seconds{{{M}}})', "{{model}}")], 12, unit="s", fill=0)
y[0] += 8
ts("Slots and running jobs by model", [
    (f'max by (model) (clusfer_model_slots{{{M}}})', "slots {{model}}"),
    (f'max by (model) (clusfer_queue_running{{{M}}})', "running {{model}}")], 0, fill=0,
   desc="Slots of the healthy instances (registry) against jobs taken and not yet answered.")
ts("Instances by model", [
    (f'max by (model) (clusfer_model_instances{{{M}}})', "registered {{model}}"),
    (f'max by (model) (clusfer_model_healthy_instances{{{M}}})', "healthy {{model}}")], 12, fill=0, draw="line")
y[0] += 8

# ---- Workers
row("Workers")
ts("Jobs / s by result", [(f'sum by (result) (rate(clusfer_worker_jobs_total{{{I},{M}}}[$__rate_interval]))', "{{result}}")], 0, unit="reqps", stack=True,
   overrides=[color("2xx", "green"), color("4xx", "orange"), color("5xx", "red"), color("failed", "dark-red"), color("retried", "yellow"),
              color("dropped", "purple"), color("cancelled", "text"), color("handed_off", "blue")])
ts("Jobs / s by instance", [(f'sum by (instance) (rate(clusfer_worker_jobs_total{{{I},{M},result!="handed_off"}}[$__rate_interval]))', "{{instance}}")], 12,
   unit="reqps", stack=True, desc="Where the work runs: owned hardware against overflow (remote) instances.")
y[0] += 8
ts("Job time by instance (p95)", [
    (f'histogram_quantile(0.95, sum by (le, instance) (rate(clusfer_worker_job_seconds_bucket{{{I},{M}}}[$__rate_interval])))', "{{instance}}")], 0, unit="s", fill=0)
ts("Slot use by instance", [
    (f'sum by (instance) (clusfer_worker_jobs_in_flight{{{I}}}) / sum by (instance) (clusfer_worker_slots{{{I}}})', "{{instance}}")], 12,
   unit="percentunit", fill=0, maxv=1, desc="Jobs running / slots. Near 100% the queue grows and overflow takes over.")
y[0] += 8
ts("Engine healthy", [(f'clusfer_worker_engine_healthy{{{I}}}', "{{instance}}")], 0, fill=0, maxv=1, draw="line",
   desc="1 while the engine passes its health check; a worker pulls jobs only then.")
ts("Engine restarts", [(f'sum by (instance) (increase(clusfer_worker_engine_restarts_total{{{I}}}[$__rate_interval]))', "{{instance}}")], 12, draw="bars", fill=80)
y[0] += 8

def var_query(name, label, query, all_=True, multi=True, include_all_value=".*"):
    return {"name": name, "label": label, "type": "query", "datasource": DS,
            "query": {"query": query, "refId": "Prom"}, "definition": query,
            "refresh": 2, "sort": 1, "includeAll": all_, "multi": multi, "allValue": include_all_value,
            "current": {"selected": True, "text": ["All"], "value": ["$__all"]}, "options": []}

dash = {
    "__inputs": [{"name": "DS_PROMETHEUS", "label": "Prometheus", "type": "datasource", "pluginId": "prometheus", "pluginName": "Prometheus"}],
    "__requires": [{"type": "grafana", "id": "grafana", "name": "Grafana", "version": "10.0.0"},
                   {"type": "datasource", "id": "prometheus", "name": "Prometheus", "version": "1.0.0"},
                   {"type": "panel", "id": "stat", "name": "Stat", "version": ""},
                   {"type": "panel", "id": "timeseries", "name": "Time series", "version": ""}],
    "title": "clusfer", "uid": "clusfer-overview", "description": "clusfer gateway, queue and worker metrics.",
    "tags": ["clusfer", "inference"], "timezone": "browser", "editable": True, "graphTooltip": 1,
    "time": {"from": "now-6h", "to": "now"}, "refresh": "30s", "schemaVersion": 39, "version": 1,
    "links": [{"title": "clusfer metrics", "type": "link", "url": "https://github.com/wankdanker/clusfer#metrics", "targetBlank": True, "icon": "doc"}],
    "templating": {"list": [
        {"name": "datasource", "label": "Prometheus", "type": "datasource", "query": "prometheus", "current": {}, "hide": 0, "refresh": 1, "regex": "", "options": []},
        var_query("model", "Model", "label_values(clusfer_requests_total, model)"),
        var_query("key", "Key", "label_values(clusfer_requests_total, key)"),
        var_query("instance", "Worker instance", "label_values(clusfer_worker_slots, instance)"),
    ]},
    "annotations": {"list": [{"builtIn": 1, "datasource": {"type": "grafana", "uid": "-- Grafana --"}, "enable": True, "hide": True,
                              "iconColor": "rgba(0, 211, 255, 1)", "name": "Annotations & Alerts", "type": "dashboard"}]},
    "panels": panels,
}
dash.pop("__inputs"); dash.pop("__requires")
json.dump(dash, open(sys.argv[1], "w"), indent=2)
print(len(panels), "panels")
