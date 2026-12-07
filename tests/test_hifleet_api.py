#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HiFleet Skills API 测试脚本（仅依赖 Python 标准库）。

使用前请先设置环境变量 HIFLEET_API_KEY（切勿将真实 Key 硬编码并提交到仓库）：
  PowerShell:
    $env:HIFLEET_API_KEY = "sk_live_xxxxxxxx"
    python tests/test_hifleet_api.py
  Bash:
    export HIFLEET_API_KEY="sk_live_xxxxxxxx"
    python tests/test_hifleet_api.py

常用示例:
  python tests/test_hifleet_api.py --tests account                 # 仅查账户余额（不扣积分）
  python tests/test_hifleet_api.py --tests account search position # 默认烟雾测试
  python tests/test_hifleet_api.py --all                           # 运行全部接口测试
  python tests/test_hifleet_api.py --tests position --mmsi 477995900
  python tests/test_hifleet_api.py --tests archive psc sanction --imo 9795610
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


DEFAULT_API_BASE = "https://api.hifleet.com"


def mask_key(api_key: str) -> str:
    if len(api_key) <= 12:
        return "***"
    return f"{api_key[:12]}***{api_key[-4:]}"


class HiFleetClient:
    """HiFleet OpenClaw / Token API 轻量客户端。"""

    def __init__(self, api_key: str, api_base: str = DEFAULT_API_BASE, timeout: int = 20) -> None:
        self.api_key = api_key.strip()
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        use_header_auth: bool = False,
        include_query_key: bool = True,
    ) -> dict[str, Any]:
        query = {k: v for k, v in (params or {}).items() if v is not None}
        if include_query_key and "api_key" not in query:
            query["api_key"] = self.api_key

        url = f"{self.api_base}{path}"
        if query:
            url = f"{url}?{urllib.parse.urlencode(query)}"

        headers = {"Accept": "application/json", "User-Agent": "Maritime-RAG-HiFleet-Test/1.0"}
        if use_header_auth:
            headers["x-api-key"] = self.api_key

        data: bytes | None = None
        if json_body is not None:
            data = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"

        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} {exc.reason} -> {body[:500]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Network error: {exc.reason}") from exc

    # 1. 账户与积分概览（免费，不扣积分）
    def account_summary(self) -> dict[str, Any]:
        return self._request(
            "GET",
            "/openclaw/account/summary",
            use_header_auth=True,
            include_query_key=False,
        )

    # 2. 搜船（船名/MMSI 关键字 -> 候选列表）
    def ship_search(self, keyword: str, i18n: str = "zh", count: int = 10) -> dict[str, Any]:
        return self._request(
            "GET",
            "/position/shipSearch",
            params={"shipname": keyword, "i18n": i18n, "count": str(count)},
        )

    # 3. 最新船位（按 9 位 MMSI）
    def get_position(self, mmsi: str) -> dict[str, Any]:
        return self._request(
            "GET",
            "/position/position/get/token",
            params={"mmsi": mmsi},
        )

    # 4. 单船档案（IMO 或 MMSI 二选一）
    def get_archive(self, *, imo: str | None = None, mmsi: str | None = None) -> dict[str, Any]:
        if not imo and not mmsi:
            raise ValueError("imo 与 mmsi 至少提供一个")
        params = {"imo": imo} if imo else {"mmsi": mmsi}
        return self._request(
            "GET",
            "/shiparchive/getShipArchiveWithEnginAndCompany",
            params=params,
        )

    # 5. 进港指南港口搜索
    def search_ports(self, *, port_name: str | None = None, port_code: str | None = None) -> dict[str, Any]:
        return self._request(
            "GET",
            "/portguide/getPort/token",
            params={"portName": port_name, "portCode": port_code},
        )

    # 6. 单船 PSC 检查（按 IMO）
    def get_psc(self, imo: str) -> dict[str, Any]:
        return self._request("GET", "/pscapi/get", params={"imo": imo})

    # 7. 制裁风险评估（按 IMO）
    def get_sanction(self, imo: str) -> dict[str, Any]:
        return self._request(
            "GET",
            "/sanction/assess/shiprisk/token",
            params={"imonumber": imo},
        )

    # 8. 海峡通航统计（默认曼德海峡 oid=24480，最近 7 天）
    def get_strait_traffic(
        self,
        *,
        oid: str = "24480",
        start_date: str | None = None,
        end_date: str | None = None,
        i18n: str = "zh",
    ) -> dict[str, Any]:
        today = dt.date.today()
        end = end_date or today.strftime("%Y-%m-%d")
        start = start_date or (today - dt.timedelta(days=6)).strftime("%Y-%m-%d")
        return self._request(
            "POST",
            "/position/statisticzonetraffic",
            params={"oid": oid, "startdate": start, "enddate": end, "i18n": i18n},
        )

    # 9. 船舶档案日批统计（例如船旗统计）
    def query_ship_archive_stats(
        self,
        intent: str = "FLAG_SHIP_COUNT",
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"intent": intent}
        if filters:
            body["filters"] = filters
        return self._request(
            "POST",
            "/api/openclaw/ship-archive/stats/query",
            json_body=body,
            use_header_auth=True,
            include_query_key=True,
        )


def _print_header(title: str) -> None:
    print(f"\n{'=' * 18} {title} {'=' * 18}")


def run_tests(args: argparse.Namespace) -> int:
    api_key = args.api_key or os.environ.get("HIFLEET_API_KEY", "").strip()
    if not api_key:
        print("错误：未检测到 HIFLEET_API_KEY，请先设置环境变量或通过 --api-key 传入。", file=sys.stderr)
        return 2

    api_base = args.api_base or os.environ.get("HIFLEET_API_BASE") or DEFAULT_API_BASE
    client = HiFleetClient(api_key=api_key, api_base=api_base, timeout=args.timeout)

    print(f"API Base: {client.api_base}")
    print(f"API Key : {mask_key(client.api_key)}")

    all_tests = [
        "account",
        "search",
        "position",
        "archive",
        "port",
        "psc",
        "sanction",
        "strait",
        "archive_stats",
    ]
    selected = all_tests if args.all else args.tests

    discovered_mmsi = args.mmsi
    discovered_imo = args.imo
    failures = 0

    for name in selected:
        try:
            if name == "account":
                _print_header("1. 账户与积分概览（免费）")
                res = client.account_summary()
                data = res.get("data") or {}
                print(f"status={res.get('status')} msg={res.get('msg')}")
                print(f"availablePoints : {data.get('availablePoints')}")
                print(f"totalUsedPoints : {data.get('totalUsedPoints')}")
                print(f"agentSummary    : {data.get('agentSummary')}")

            elif name == "search":
                _print_header(f"2. 搜船 ({args.ship_keyword})")
                res = client.ship_search(args.ship_keyword, count=5)
                ships = res.get("list") or []
                print(f"result={res.get('result')} num={res.get('num')} 返回={len(ships)} 条")
                for s in ships[:5]:
                    print(
                        f"  - 船名={s.get('name')} | MMSI={s.get('mmsi')} | "
                        f"IMO={s.get('imonumber')} | 船型={s.get('type')} | 船旗={s.get('dn')}"
                    )
                if ships:
                    if not discovered_mmsi and ships[0].get("mmsi"):
                        discovered_mmsi = str(ships[0]["mmsi"])
                    if not discovered_imo:
                        for s in ships:
                            if s.get("imonumber"):
                                discovered_imo = str(s["imonumber"])
                                break

            elif name == "position":
                mmsi = discovered_mmsi or "477995900"
                _print_header(f"3. 实时船位 (MMSI={mmsi})")
                res = client.get_position(mmsi)
                pos = res.get("list") or {}
                print(f"result={res.get('result')}")
                if isinstance(pos, dict) and pos:
                    if not discovered_imo and pos.get("imonumber"):
                        discovered_imo = str(pos["imonumber"])
                    print(
                        f"船名={pos.get('n')} | MMSI={pos.get('m')} | IMO={pos.get('imonumber')} | "
                        f"航速={pos.get('sp')}kn | 状态={pos.get('status')} | "
                        f"目的港={pos.get('destination')} | 更新时间={pos.get('ti')}"
                    )
                else:
                    print(json.dumps(res, ensure_ascii=False)[:400])

            elif name == "archive":
                _print_header(f"4. 单船档案 (IMO={discovered_imo or '-'}, MMSI={discovered_mmsi or '-'})")
                res = client.get_archive(imo=discovered_imo or None, mmsi=discovered_mmsi or "477995900")
                blocks = res.get("data") or []
                print(f"status={res.get('status')} msg={res.get('msg')} 分类数={len(blocks)}")
                for b in blocks[:5]:
                    print(f"  - {b.get('key')}: {b.get('labelZh')} ({len(b.get('value') or [])} 项)")

            elif name == "port":
                _print_header(f"5. 进港指南检索 (portCode={args.port_code})")
                res = client.search_ports(port_code=args.port_code)
                items = res.get("data") or res.get("list") or []
                print(f"keys={list(res.keys())} 命中={len(items) if isinstance(items, list) else 'N/A'}")
                if isinstance(items, list):
                    for p in items[:3]:
                        print(f"  - {json.dumps(p, ensure_ascii=False)[:180]}")

            elif name == "psc":
                imo = discovered_imo or "9795610"
                _print_header(f"6. 单船 PSC 检查 (IMO={imo})")
                res = client.get_psc(imo)
                items = res.get("data") or res.get("list") or []
                print(f"status={res.get('status')} result={res.get('result')} 条数={len(items) if isinstance(items, list) else 'N/A'}")
                if isinstance(items, list) and items:
                    print(f"  首条示例: {json.dumps(items[0], ensure_ascii=False)[:220]}")

            elif name == "sanction":
                imo = discovered_imo or "9795610"
                _print_header(f"7. 制裁风险评估 (IMO={imo})")
                res = client.get_sanction(imo)
                print(json.dumps(res, ensure_ascii=False)[:300])

            elif name == "strait":
                _print_header("8. 曼德海峡近 7 日通航统计")
                res = client.get_strait_traffic(oid="24480")
                print(f"keys={list(res.keys())}")
                print(json.dumps(res, ensure_ascii=False)[:300])

            elif name == "archive_stats":
                _print_header("9. 船舶档案统计 (FLAG_SHIP_COUNT)")
                res = client.query_ship_archive_stats("FLAG_SHIP_COUNT", {"flagName": "Liberia"})
                print(f"status={res.get('status')} msg={res.get('msg')}")
                print(json.dumps(res.get("data"), ensure_ascii=False)[:300])

            else:
                print(f"未知测试项: {name}")
                failures += 1
        except Exception as exc:
            failures += 1
            print(f"[FAILED] {name}: {exc}", file=sys.stderr)

    print(f"\n测试完成：共执行 {len(selected)} 项，失败 {failures} 项。")
    return 1 if failures else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HiFleet Skills API 测试脚本")
    parser.add_argument(
        "--tests",
        nargs="+",
        default=["account", "search", "position"],
        help="要运行的测试项（默认: account search position）",
    )
    parser.add_argument("--all", action="store_true", help="运行全部 9 项接口测试（会消耗少量积分）")
    parser.add_argument("--api-key", default="", help="可选：命令行覆盖 HIFLEET_API_KEY")
    parser.add_argument("--api-base", default="", help="可选：覆盖 HIFLEET_API_BASE")
    parser.add_argument("--ship-keyword", default="COSCO", help="搜船关键字（默认: COSCO）")
    parser.add_argument("--mmsi", default="", help="指定测试用 MMSI")
    parser.add_argument("--imo", default="", help="指定测试用 IMO")
    parser.add_argument("--port-code", default="CNSHA", help="测试用港口代码（默认: CNSHA）")
    parser.add_argument("--timeout", type=int, default=20, help="HTTP 超时秒数")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_tests(parse_args()))
