# ruff: noqa: E501
# {
#   "責務": {
#     "taxonomy": "資産を、複数の分類軸(地域・目的・エコシステム・気候帯など)に重ねて所属させ、資産→群の引き当てと、所属の行列を返す静的な分類"
#   },
#   "補足": [
#     "分類は config/groups/*.toml。1資産は1つの軸の中でも複数の群に属してよい(multi軸)",
#     "地理は任意の深さの木(geography.toml)。層ごとの軸 geo_<層の名前> と geo_d<深さ>、属性の軸(気候帯・半球・時間帯・サマータイム・祝日の暦)を自動で作る",
#     "属性は木の祖先から継承する(子が書いたらそれを使う)",
#     "為替ペア(AUD_JPY)は、円でない側の通貨の分類を引く(両方が円でなければ基準通貨)。暗号資産の BTC_JPY・BTCUSDT・BTC-USD は BTC へ寄せる",
#     "確信度: 軸ごと(axes.*.confidence)と資産ごと(conf)を掛けた値を confidence() で返す"
#   ]
# }
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_DIR = Path(__file__).resolve().parents[3] / "config" / "groups"


# {
#   "責務": {"AxisInfo": "分類軸1本の説明(名前・適用クラス・複数所属の可否・出典・確信度)"},
#   "フィールド": {"name": "軸の名前", "cls": "適用するクラス('*'は全部)", "multi": "複数の群に属してよいか", "description": "説明", "source": "出典", "confidence": "軸の確信度(0〜1)", "origin": "static=ファイルに書いた軸、geo_level=木の層、geo_depth=木の深さ、geo_attr=木の属性"}
# }
@dataclass(frozen=True)
class AxisInfo:
    name: str
    cls: str
    multi: bool
    description: str
    source: str
    confidence: float
    origin: str = "static"
    attr: str = ""


# {
#   "責務": {"Taxonomy": "分類の全体。読み込み、引き当て、所属の行列、確信度、網羅の確認を持つ"},
#   "フィールド": {"axes": "軸の名前→AxisInfo", "assets": "資産コード→{class,name,traded,data,g,conf}", "nodes": "地理の節点", "places": "資産→節点", "events": "公開の出来事の一覧"}
# }
class Taxonomy:
    # {
    #   "責務": {"__init__": "読み込んだ辞書から分類を組み立てる(普通は load を使う)"},
    #   "引数": {"axes": "軸の辞書", "assets": "資産の辞書", "nodes": "地理の節点", "places": "資産→節点", "events": "出来事の一覧"}
    # }
    def __init__(self, axes, assets, nodes, places, events):
        self.axes: dict[str, AxisInfo] = axes
        self.assets: dict[str, dict] = assets
        self.nodes: dict[str, dict] = nodes
        self.places: dict[str, str] = places
        self.events: list[dict] = events
        self._add_geo_axes()

    # {
    #   "責務": {"load": "config/groups/*.toml を読み、Taxonomy を作る"},
    #   "引数": {"directory": "分類ファイルのディレクトリ(省略時は既定)"},
    #   "戻り値": {"taxonomy": "Taxonomy"},
    #   "エラー": "軸が未定義の群を資産が使っていたら ValueError"
    # }
    @classmethod
    def load(cls, directory: str | Path | None = None) -> Taxonomy:
        d = Path(directory) if directory else DEFAULT_DIR
        axes: dict[str, AxisInfo] = {}
        assets: dict[str, dict] = {}
        nodes: dict[str, dict] = {}
        places: dict[str, str] = {}
        events: list[dict] = []
        extra: dict[str, dict] = {}
        for f in sorted(d.glob("*.toml")):
            doc = tomllib.loads(f.read_text(encoding="utf-8"))
            for name, a in doc.get("axes", {}).items():
                axes[name] = AxisInfo(
                    name=name, cls=a.get("class", "*"), multi=bool(a.get("multi", False)),
                    description=a.get("description", ""), source=a.get("source", ""),
                    confidence=float(a.get("confidence", 0.5)),
                    origin="geo_attr" if a.get("source") == "geo" else "static", attr=a.get("attr", ""),
                )  # fmt: skip
            for sym, a in doc.get("assets", {}).items():
                g = {
                    k: (tuple(v) if isinstance(v, list) else (v,))
                    for k, v in a.get("g", {}).items()
                }
                assets[sym] = {
                    "class": a.get("class", ""), "name": a.get("name", sym), "traded": bool(a.get("traded", True)),
                    "data": list(a.get("data", [])), "g": g, "conf": float(a.get("conf", 1.0)),
                }  # fmt: skip
            nodes.update(doc.get("nodes", {}))
            places.update(doc.get("places", {}))
            events += doc.get("events", [])
            for sym, g in doc.get("extra", {}).items():
                extra.setdefault(sym, {}).update(g)
        for sym, g in extra.items():
            if sym in assets:
                for k, v in g.items():
                    assets[sym]["g"][k] = tuple(v) if isinstance(v, list) else (v,)
        t = cls(axes, assets, nodes, places, events)
        t.validate()
        return t

    # {
    #   "責務": {"validate": "資産が使う軸が定義されているか、地理の木が循環していないかを確かめる"},
    #   "エラー": "未定義の軸、未知の親、場所の節点が無い、のとき ValueError"
    # }
    def validate(self) -> None:
        for sym, a in self.assets.items():
            for ax in a["g"]:
                if ax not in self.axes:
                    raise ValueError(f"{sym}: 未定義の軸 {ax}")
                if not self.axes[ax].multi and len(a["g"][ax]) > 1:
                    raise ValueError(f"{sym}: 単一所属の軸 {ax} に複数の群")
        for n, v in self.nodes.items():
            if "parent" in v and v["parent"] not in self.nodes:
                raise ValueError(f"節点 {n} の親 {v['parent']} が無い")
            self.path(n)
        for sym, n in self.places.items():
            if n not in self.nodes:
                raise ValueError(f"{sym} の場所 {n} が木に無い")

    # {
    #   "責務": {"path": "節点から根(world)までの経路を、根から順に返す(循環があれば例外)"},
    #   "引数": {"node": "節点の名前"}, "戻り値": {"path": "根→節点の名前の列"}
    # }
    def path(self, node: str) -> list[str]:
        out = [node]
        while "parent" in self.nodes[out[-1]]:
            p = self.nodes[out[-1]]["parent"]
            if p in out:
                raise ValueError(f"地理の木に循環: {p}")
            out.append(p)
        return out[::-1]

    # {
    #   "責務": {"_add_geo_axes": "地理の木の層の名前・深さから、軸(geo_<層>、geo_d<深さ>)を自動で作る"},
    #   "副作用": "self.axes に軸を足す"
    # }
    def _add_geo_axes(self) -> None:
        levels = sorted({v["level"] for v in self.nodes.values()} - {"world"})
        maxd = max((len(self.path(n)) - 1 for n in self.nodes), default=0)
        for lv in levels:
            self.axes[f"geo_{lv}"] = AxisInfo(
                f"geo_{lv}", "*", False, f"地理の木の『{lv}』の層", "config/groups/geography.toml", 0.7, "geo_level"
            )  # fmt: skip
        for k in range(1, maxd + 1):
            self.axes[f"geo_d{k}"] = AxisInfo(
                f"geo_d{k}", "*", False, f"地理の木の深さ{k}(世界=0)", "config/groups/geography.toml", 0.7, "geo_depth"
            )  # fmt: skip

    # {
    #   "責務": {"normalize": "銘柄名を、分類のキーへ寄せる(BTC_JPY→BTC、BTCUSDT→BTC、AUD_JPY→AUD、gmo:BTC→BTC)"},
    #   "引数": {"symbol": "銘柄名", "leg": "為替ペアで引く側(non_jpy=円でない側、base、quote)"},
    #   "戻り値": {"key": "分類のキー。見つからなければ None"}
    # }
    def normalize(self, symbol: str, leg: str = "non_jpy") -> str | None:
        s = symbol.split(":")[-1].strip()
        if s.startswith("FX_"):
            s = s[3:]
        if s in self.assets:
            return s
        for suf in ("_JPY", "USDT", "-USD", "_USD"):
            if (
                s.endswith(suf)
                and s[: -len(suf)] in self.assets
                and self.assets[s[: -len(suf)]]["class"] == "crypto"
            ):
                return s[: -len(suf)]
        u = s.replace("_", "").replace("/", "").upper()
        if len(u) == 6 and u[:3] in self.assets and u[3:] in self.assets:
            base, quote = u[:3], u[3:]
            if leg == "quote":
                return quote
            if leg == "non_jpy" and base == "JPY":
                return quote
            return base
        return None

    # {
    #   "責務": {"groups_of": "資産の、ある軸での所属群(複数あり)を返す。無ければ空"},
    #   "引数": {"symbol": "銘柄名", "axis": "軸の名前", "leg": "為替ペアの側"},
    #   "戻り値": {"groups": "群の名前のタプル"}
    # }
    def groups_of(self, symbol: str, axis: str, leg: str = "non_jpy") -> tuple[str, ...]:
        key = self.normalize(symbol, leg)
        if key is None:
            return ()
        info = self.axes.get(axis)
        if info is None:
            raise KeyError(f"未知の軸: {axis}")
        if info.origin in ("geo_level", "geo_depth", "geo_attr"):
            return self._geo_groups(key, info)
        return self.assets[key]["g"].get(axis, ())

    # {
    #   "責務": {"_geo_groups": "資産の場所の節点から、層・深さ・属性(祖先から継承)の群を引く"},
    #   "引数": {"key": "分類のキー", "info": "AxisInfo"}, "戻り値": {"groups": "群のタプル。場所が無ければ空"}
    # }
    def _geo_groups(self, key: str, info: AxisInfo) -> tuple[str, ...]:
        node = self.places.get(key)
        if node is None:
            return ()
        p = self.path(node)
        if info.origin == "geo_level":
            lv = info.name[4:]
            hit = [n for n in p if self.nodes[n]["level"] == lv]
            return (hit[-1],) if hit else ()
        if info.origin == "geo_depth":
            k = int(info.name[5:])
            return (p[k],) if k < len(p) else ()
        for n in reversed(p):
            if info.attr in self.nodes[n]:
                return (self.nodes[n][info.attr],)
        return ()

    # {
    #   "責務": {"primary": "ある軸の主な群(最初の群)を返す。無ければ None"},
    #   "引数": {"symbol": "銘柄名", "axis": "軸"}, "戻り値": {"group": "群の名前"}
    # }
    def primary(self, symbol: str, axis: str, leg: str = "non_jpy") -> str | None:
        g = self.groups_of(symbol, axis, leg)
        return g[0] if g else None

    # {
    #   "責務": {"confidence": "分類の確信度(軸の確信度×資産の確信度)を返す"},
    #   "引数": {"symbol": "銘柄名", "axis": "軸"}, "戻り値": {"c": "0〜1。未分類は0"}
    # }
    def confidence(self, symbol: str, axis: str) -> float:
        key = self.normalize(symbol)
        if key is None or not self.groups_of(symbol, axis):
            return 0.0
        return self.axes[axis].confidence * self.assets[key]["conf"]

    # {
    #   "責務": {"labels": "銘柄の並びを、軸の主な群の整数(0=未分類、1以上=群)へ直す"},
    #   "引数": {"symbols": "銘柄名の並び", "axis": "軸", "leg": "為替ペアの側"},
    #   "戻り値": {"labels": "整数配列", "names": "群の名前(番号-1の位置)"}
    # }
    def labels(self, symbols, axis: str, leg: str = "non_jpy") -> tuple[np.ndarray, list[str]]:
        prim = [self.primary(s, axis, leg) for s in symbols]
        names = sorted({p for p in prim if p is not None})
        pos = {n: i + 1 for i, n in enumerate(names)}
        return np.array([pos.get(p, 0) for p in prim], dtype=np.int64), names

    # {
    #   "責務": {"membership": "銘柄×群の所属の行列(複数所属を許す)を返す"},
    #   "引数": {"symbols": "銘柄名の並び", "axis": "軸", "leg": "為替ペアの側"},
    #   "戻り値": {"M": "(銘柄数, 群数)の0/1の行列", "names": "群の名前"}
    # }
    def membership(self, symbols, axis: str, leg: str = "non_jpy") -> tuple[np.ndarray, list[str]]:
        gs = [self.groups_of(s, axis, leg) for s in symbols]
        names = sorted({g for t in gs for g in t})
        pos = {n: i for i, n in enumerate(names)}
        m = np.zeros((len(symbols), len(names)))
        for i, t in enumerate(gs):
            for g in t:
                m[i, pos[g]] = 1.0
        return m, names

    # {
    #   "責務": {"members": "ある軸のある群に属する資産のキーの一覧を返す"},
    #   "引数": {"axis": "軸", "group": "群の名前"}, "戻り値": {"keys": "資産のキーの一覧"}
    # }
    def members(self, axis: str, group: str) -> list[str]:
        return [k for k in self.assets if group in self.groups_of(k, axis)]

    # {
    #   "責務": {"classified_axes": "資産に適用できる軸のうち、実際に群が付く軸の名前を返す"},
    #   "引数": {"symbol": "銘柄名"}, "戻り値": {"axes": "軸の名前の一覧"}
    # }
    def classified_axes(self, symbol: str) -> list[str]:
        return [a for a in self.axes if self.groups_of(symbol, a)]

    # {
    #   "責務": {"coverage": "銘柄の一覧のうち、分類のキーに寄せられない銘柄と、軸ごとの分類済みの数を返す"},
    #   "引数": {"symbols": "銘柄名の一覧"},
    #   "戻り値": {"missing": "寄せられない銘柄", "per_axis": "軸→分類済みの数"}
    # }
    def coverage(self, symbols) -> tuple[list[str], dict[str, int]]:
        missing = [s for s in symbols if self.normalize(s) is None]
        ok = [s for s in symbols if self.normalize(s) is not None]
        return missing, {a: sum(1 for s in ok if self.groups_of(s, a)) for a in self.axes}

    # {
    #   "責務": {"data_symbols": "データの取得元の銘柄(data欄)の一覧を返す(網羅の確認用)"},
    #   "戻り値": {"syms": "『取得元:銘柄』の文字列の集合"}
    # }
    def data_symbols(self) -> set[str]:
        return {d for a in self.assets.values() for d in a["data"]}


_CACHE: dict[str, Taxonomy] = {}


# {
#   "責務": {"load_default": "既定の分類を読む(同じプロセスでは1回だけ)"},
#   "戻り値": {"taxonomy": "Taxonomy"}
# }
def load_default() -> Taxonomy:
    if "d" not in _CACHE:
        _CACHE["d"] = Taxonomy.load()
    return _CACHE["d"]
