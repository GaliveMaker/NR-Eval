"""Environment-configured chat-completions HTTP client with bounded retries."""

from __future__ import annotations
import datetime as dt, json, os, time, urllib.request, urllib.error, urllib.parse
from .data import read_json, digest


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def resolve_model(config_path, name):
    data = read_json(config_path)
    if name not in data["models"]:
        raise ValueError("模型不在配置中：" + name)
    cfg = dict(data["models"][name])
    cfg["name"] = name
    for target, var in [
        ("base_url", "base_url_env"),
        ("model", "model_env"),
        ("api_key", "api_key_env"),
    ]:
        if cfg.get(var):
            cfg[target] = os.environ.get(cfg[var], cfg.get(target, ""))
    if not all(cfg.get(k) for k in ["base_url", "model", "api_key"]):
        raise ValueError("请设置所选模型的BASE_URL、MODEL和API_KEY环境变量")
    if (
        cfg.get("inference_mode") == "thinking"
        and not cfg.get("extra_body")
        and not cfg.get("thinking_enabled_by_default", False)
    ):
        raise ValueError(
            "请按平台说明配置extra_body中的思考模式参数；若服务端默认开启，设置thinking_enabled_by_default=true"
        )
    url = urllib.parse.urlparse(cfg["base_url"])
    if url.scheme not in ["https", "http"] or not url.hostname:
        raise ValueError("无效接口地址")
    if url.scheme == "http" and url.hostname not in ["localhost", "127.0.0.1", "::1"]:
        raise ValueError("远程接口请使用HTTPS")
    return cfg


def model_fingerprint(cfg, parameters):
    return digest({"base_url": cfg["base_url"], "model": cfg["model"], "parameters": parameters})


def chat(cfg, messages, parameters):
    payload = {"model": cfg["model"], "messages": messages, "stream": False, **parameters}
    if not cfg.get("supports_temperature", True):
        payload.pop("temperature", None)
    payload.update(cfg.get("extra_body", {}))
    if payload.get("stream") is not False:
        raise ValueError("本程序使用非流式接口")
    endpoint = cfg["base_url"].rstrip("/") + "/chat/completions"
    host = urllib.parse.urlparse(endpoint).netloc

    class SameHost(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, request, fp, code, msg, headers, newurl):
            if urllib.parse.urlparse(newurl).netloc != host:
                raise RuntimeError("接口跨主机重定向")
            return super().redirect_request(request, fp, code, msg, headers, newurl)

    opener = urllib.request.build_opener(SameHost())
    last_error = None
    for attempt in range(int(cfg.get("retries", 4))):
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": "Bearer " + cfg["api_key"],
                "Content-Type": "application/json",
            },
        )
        try:
            started = utc_now()
            with opener.open(request, timeout=cfg.get("timeout", 180)) as response:
                raw = json.load(response)
            choice = raw["choices"][0]
            if choice.get("finish_reason") not in ["stop", "end_turn"]:
                raise ValueError("模型输出未正常结束：" + str(choice.get("finish_reason")))
            content = choice["message"].get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("模型返回空正文")
            return content, {
                "requested_model": cfg["model"],
                "returned_model": raw.get("model"),
                "requested_at": started,
                "response_id": raw.get("id"),
                "parameters": {k: v for k, v in payload.items() if k not in ["messages"]},
                "usage": raw.get("usage", {}),
            }
        except urllib.error.HTTPError as exc:
            last_error = "HTTP " + str(exc.code)
            if exc.code not in [408, 429, 500, 502, 503, 504]:
                raise RuntimeError(last_error) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError, KeyError) as exc:
            last_error = type(exc).__name__
        if attempt + 1 < int(cfg.get("retries", 4)):
            time.sleep(min(20, 2**attempt))
    raise RuntimeError("接口调用失败：" + str(last_error))
