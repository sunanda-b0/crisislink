"""Per-message NLP + geocoding used by the simulator and the API (Layers 2-4).

``process`` runs every message through: cleaning -> language ID -> frozen-encoder
embedding -> urgency probability (logistic-regression head, Phase 3) -> rule entities
-> geocoding. The embedding is reused by dedup. Timings are kept for the spec's
end-to-end latency and throughput metrics.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from crisislink.common.config import Config
from crisislink.preprocessing.clean import clean_text


@dataclass
class Processed:
    frame: pd.DataFrame  # one row per message (see process)
    emb: np.ndarray  # sentence embeddings (dedup encoder), row-aligned with frame
    seconds: dict[str, float]  # total time per stage


class Pipeline:
    def __init__(self, cfg: Config, extra_runs: tuple[str, ...] = (), city: str = "bengaluru"):
        import joblib

        from crisislink.nlp.encoders import Encoder, download

        eng = cfg.simulation.engine
        self._load_places(cfg, city)
        self.urgency_key = eng.urgency_encoder
        head_dir = cfg.path("models") / "encoder_heads"
        self.heads = {}
        for run in (eng.urgency_run, *extra_runs):
            path = head_dir / f"{self.urgency_key}__{run}.joblib"
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path}: run `python evaluation/run_all.py --only encoder_heads`"
                )
            self.heads[run] = joblib.load(path)
        self.main_run = eng.urgency_run
        from crisislink.preprocessing.langid import load_langid

        self.lid = load_langid(cfg)
        self.dedup_key = cfg.app.dedup.embedding_model
        hc = cfg.app.encoder_heads
        self.max_length = hc.max_length if hc else 64  # as the heads were trained
        self.encoders = {
            k: Encoder(k, download(cfg, k), max_length=self.max_length)
            for k in {self.urgency_key, self.dedup_key}
        }

    def _load_places(self, cfg: Config, city: str) -> None:
        from crisislink.geocoding.gazetteer import build_gazetteer, common_words, places_file
        from crisislink.geocoding.geocoder import Geocoder
        from crisislink.nlp.rules import load_aliases

        data = cfg.path("data")
        self.city = cfg.city(city)
        # the hand-made aliases (and the rule extractor's place list) exist for Bengaluru
        # only; other cities rely on OSM names and the free-text scan (D49)
        aliases = data / "gazetteer" / "aliases.csv" if self.city.aliases else None
        raw = [places_file(data, city)]
        self.geo = Geocoder(build_gazetteer(raw, aliases), common_words=common_words(data))
        self.aliases = load_aliases(aliases) if aliases else None

    def for_city(self, cfg: Config, city: str) -> Pipeline:
        """The same models with another city's place names (D51); models are shared."""
        other = copy.copy(self)
        other._load_places(cfg, city)
        return other

    def process(self, msgs: pd.DataFrame) -> Processed:
        """``msgs`` needs ``message_id`` and ``text``."""
        if len(msgs) == 0:  # live session start: an empty frame with every column
            cols = ["clean", "lang_detected", "p_actionable", "category_pred", "entities",
                    "lat", "lon", "place"] + [f"p_actionable__{r}" for r in self.heads]  # fmt: skip
            out = msgs.copy()
            for c in cols:
                out[c] = pd.Series(dtype=float if c.startswith(("p_", "lat", "lon")) else object)
            return Processed(out.reset_index(drop=True), np.zeros((0, 0), np.float32), {})
        from crisislink.nlp.rules import extract
        from crisislink.preprocessing.langid import detect

        t: dict[str, float] = {}
        t0 = time.perf_counter()
        clean = [clean_text(x) for x in msgs["text"]]
        langs = [detect(x, self.lid) for x in msgs["text"]]
        t["clean_langid"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        embs = {k: e.encode(clean) for k, e in self.encoders.items()}
        t["embed"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        x = embs[self.urgency_key]
        p_act = {}
        for run, heads in self.heads.items():
            head = heads["actionable"]
            p_act[run] = head.predict_proba(x)[:, list(head.classes_).index(True)]
        category = self.heads[self.main_run]["category"].predict(x)
        t["classify"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        ents = [extract(x, self.aliases) for x in msgs["text"]]
        t["entities"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        lat, lon, place = [], [], []
        for text, es in zip(msgs["text"], ents, strict=True):
            mentions = [e.text for e in es if e.type == "LOCATION"]
            # no hand-made alias in the text: look for any place name of the city (D47)
            m = self.geo.geocode(mentions or self.geo.find_mentions(text))
            lat.append(m.lat if m else np.nan)
            lon.append(m.lon if m else np.nan)
            place.append(m.name if m else "")
        t["geocode"] = time.perf_counter() - t0

        out = msgs.copy()
        out["clean"] = clean
        out["lang_detected"] = langs
        out["p_actionable"] = p_act[self.main_run]
        for run, p in p_act.items():
            out[f"p_actionable__{run}"] = p
        out["category_pred"] = category
        out["entities"] = ents
        out["lat"], out["lon"], out["place"] = lat, lon, place
        return Processed(out.reset_index(drop=True), embs[self.dedup_key], t)
