"""Configuration loading for CrisisLink.

Two sources, kept deliberately separate:

* YAML files in ``configs/`` hold experiment settings (models, weights, scenarios).
  They are committed so every result can be reproduced from the repo.
  ``configs/local.yaml`` (gitignored) may override ``default.yaml`` per machine.
* Environment variables / ``.env`` hold secrets and machine-specific values
  (tokens, database URL). They are never committed.

Usage::

    from crisislink.common.config import get_config
    cfg = get_config()
    cfg.app.seed, cfg.priority.weights.urgency, cfg.env.database_url
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# --------------------------------------------------------------------------- paths


def find_project_root(start: Path | None = None) -> Path:
    """Return the project root (the folder holding ``pyproject.toml`` and ``configs/``).

    Order: ``CRISISLINK_ROOT`` env var, then the current directory and its parents,
    then the location of this file and its parents.
    """
    env_root = os.environ.get("CRISISLINK_ROOT")
    if env_root:
        return Path(env_root).resolve()
    candidates = [start or Path.cwd(), Path(__file__)]
    for base in candidates:
        base = base.resolve()
        for folder in [base, *base.parents]:
            if (folder / "pyproject.toml").is_file() and (folder / "configs").is_dir():
                return folder
    raise FileNotFoundError(
        "Could not find the CrisisLink project root. Run from inside the repo "
        "or set CRISISLINK_ROOT."
    )


# --------------------------------------------------------------------------- schema


class _Strict(BaseModel):
    """Base model that rejects unknown keys, so typos in YAML fail loudly."""

    model_config = ConfigDict(extra="forbid")


class PathsConfig(_Strict):
    data_dir: str = "data"
    models_dir: str = "models"
    logs_dir: str = "logs"
    results_dir: str = "evaluation/results"


class LoggingConfig(_Strict):
    level: str = "INFO"
    file: str = "crisislink.log"
    mask_pii: bool = True
    max_bytes: int = 5_000_000
    backup_count: int = 3


class ModelSpec(_Strict):
    """One entry of the model registry."""

    id: str
    role: str
    runtime: Literal["cpu", "colab"]
    licence: str
    source: Literal["huggingface", "url"] = "huggingface"
    url: str | None = None
    gated: bool = False
    optional: bool = False
    revision: str | None = None
    # url models only: pinned checksum and file location under models/
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    path: str | None = None

    @model_validator(mode="after")
    def _url_needed(self) -> ModelSpec:
        if self.source == "url" and not self.url:
            raise ValueError(f"model {self.id}: source 'url' requires a url")
        return self


class NLPConfig(_Strict):
    encoder: str
    ner_baseline: str


class ASRConfig(_Strict):
    kn: str
    hi: str
    default: str


class PreprocessingConfig(_Strict):
    langid_model: str
    asr: ASRConfig


class DedupConfig(_Strict):
    """Spatio-temporal text dedup (spec Layer 5). Two reports join when text cosine >=
    text_threshold AND distance <= distance_km AND arrival gap <= window_minutes."""

    embedding_model: str
    compare_models: list[str] = Field(default_factory=list)  # ablation encoders
    text_threshold: float = Field(default=0.5, ge=-1, le=1)
    distance_km: float = Field(default=0.3, gt=0)
    window_minutes: float = Field(default=180.0, gt=0)
    grid_text: list[float] = Field(default_factory=lambda: [0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    grid_km: list[float] = Field(default_factory=lambda: [0.3, 0.5, 1.0])
    grid_minutes: list[float] = Field(default_factory=lambda: [60.0, 120.0, 240.0, 1440.0])
    cv_folds: int = Field(default=4, ge=2)


class GeocodingConfig(_Strict):
    embedding_model: str


class BaselineRun(_Strict):
    """One TF-IDF baseline training setting (Phase 2)."""

    train_langs: Literal["all", "en"] = "all"  # "en": English training rows only
    weak_category: bool = False  # fill missing categories from weak_category (D15)
    romanised_key: bool = False  # apply clean.romanised_key before the vectorisers
    synthetic: bool = False  # add data/synthetic/train_messages.csv to training (D52)


class BaselinesConfig(_Strict):
    """TF-IDF + linear model baselines (spec Phase 2.1)."""

    word_ngrams: tuple[int, int] = (1, 2)
    char_ngrams: tuple[int, int] = (2, 5)
    max_word_features: int = Field(default=200_000, gt=0)
    max_char_features: int = Field(default=300_000, gt=0)
    lr_c: list[float] = Field(min_length=1)
    svm_c: list[float] = Field(min_length=1)
    runs: dict[str, BaselineRun] = Field(min_length=1)
    main_run: str

    @model_validator(mode="after")
    def _main_run_exists(self) -> BaselinesConfig:
        if self.main_run not in self.runs:
            raise ValueError(f"main_run {self.main_run!r} is not one of {sorted(self.runs)}")
        return self


class EncoderHeadsConfig(_Strict):
    """Frozen multilingual encoders + linear heads (Phase 3, D33)."""

    encoders: list[str] = Field(min_length=1)  # keys in `models`
    max_length: int = Field(default=64, gt=8)
    batch_size: int = Field(default=64, gt=0)
    lr_c: list[float] = Field(min_length=1)
    runs: dict[str, BaselineRun] = Field(min_length=1)  # romanised_key is ignored here
    main_run: str
    fewshot_folds: int = Field(default=5, ge=2)  # Kannada few-shot: card-grouped folds
    fewshot_weight: float = Field(default=20.0, gt=0)  # sample weight of a gold row
    synthetic_encoders: list[str] = Field(default_factory=lambda: ["minilm"])  # D52 step

    @model_validator(mode="after")
    def _main_run_exists(self) -> EncoderHeadsConfig:
        if self.main_run not in self.runs:
            raise ValueError(f"main_run {self.main_run!r} is not one of {sorted(self.runs)}")
        return self


class DatasetFile(_Strict):
    """One downloadable file of a public dataset, pinned by SHA-256."""

    url: str
    path: str  # relative to data/raw/
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class DatasetSpec(_Strict):
    """One public dataset (Phase 1). Files are downloaded by ``python -m crisislink fetch-data``."""

    description: str
    homepage: str
    licence: str
    files: list[DatasetFile] = Field(min_length=1)
    # Events (sub-folders) held out as the test split, for cross-disaster testing.
    test_events: list[str] = Field(default_factory=list)
    # Fraction of the non-test rows used as dev, when the dataset has no dev split.
    dev_fraction: float | None = Field(default=None, gt=0, lt=1)


class AppConfig(_Strict):
    """Contents of ``configs/default.yaml``."""

    project_name: str
    seed: int
    paths: PathsConfig = Field(default_factory=PathsConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    nlp: NLPConfig
    preprocessing: PreprocessingConfig
    dedup: DedupConfig
    geocoding: GeocodingConfig
    baselines: BaselinesConfig | None = None
    encoder_heads: EncoderHeadsConfig | None = None
    models: dict[str, ModelSpec]
    datasets: dict[str, DatasetSpec] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _model_keys_exist(self) -> AppConfig:
        refs = {
            "nlp.encoder": self.nlp.encoder,
            "nlp.ner_baseline": self.nlp.ner_baseline,
            "preprocessing.langid_model": self.preprocessing.langid_model,
            "preprocessing.asr.kn": self.preprocessing.asr.kn,
            "preprocessing.asr.hi": self.preprocessing.asr.hi,
            "preprocessing.asr.default": self.preprocessing.asr.default,
            "dedup.embedding_model": self.dedup.embedding_model,
            "geocoding.embedding_model": self.geocoding.embedding_model,
        }
        missing = {k: v for k, v in refs.items() if v not in self.models}
        if missing:
            raise ValueError(f"config refers to unknown model keys: {missing}")
        return self

    def model(self, key: str) -> ModelSpec:
        """Return the registry entry for ``key`` (e.g. ``cfg.app.model(cfg.app.nlp.encoder)``)."""
        return self.models[key]


class LabelRule(_Strict):
    """What one source label means in CrisisLink terms. ``None`` = the label says nothing."""

    drop: bool = False  # discard rows with this label (e.g. "dont_know_cant_judge")
    category: str | None = None
    actionable: bool | None = None  # a genuine request for help (task A)
    informative: bool | None = None  # crisis-related and informative (auxiliary)
    lossy: bool = False  # the mapping loses or blurs information (see CHANGELOG D1)
    note: str | None = None


class SourceMapping(_Strict):
    """Per source dataset: field name -> source label -> rule. Every label must be listed."""

    fields: dict[str, dict[str, LabelRule]] = Field(min_length=1)
    # Multi-label sources: when several fields give a category, the first in this list wins.
    # Must list every category the fields use.
    category_priority: list[str] | None = None

    @model_validator(mode="after")
    def _priority_complete(self) -> SourceMapping:
        if self.category_priority is None:
            return self
        used = {
            rule.category
            for labels in self.fields.values()
            for rule in labels.values()
            if rule.category is not None
        }
        missing = used - set(self.category_priority)
        if missing:
            raise ValueError(f"category_priority is missing categories {sorted(missing)}")
        return self


class WeakCategoryConfig(_Strict):
    """Keyword rules giving a *weak* need type to actionable rows that have no category.

    A row gets a weak category only when the keywords of exactly one category match.
    Keywords are matched case-insensitively at the start of a word (``evacuat`` matches
    ``evacuate`` and ``evacuation``).
    """

    keywords: dict[str, list[str]] = Field(min_length=1)


class LabelMappingConfig(_Strict):
    """Contents of ``configs/label_mapping.yaml``."""

    categories: list[str] = Field(min_length=2)
    sources: dict[str, SourceMapping] = Field(default_factory=dict)
    weak_category: WeakCategoryConfig | None = None

    @model_validator(mode="after")
    def _categories_known(self) -> LabelMappingConfig:
        known = set(self.categories)
        if "other" not in known:
            raise ValueError("categories must include 'other'")
        for src, mapping in self.sources.items():
            unknown = set(mapping.category_priority or []) - known
            if unknown:
                raise ValueError(f"{src}.category_priority: unknown categories {sorted(unknown)}")
            for field, labels in mapping.fields.items():
                for label, rule in labels.items():
                    if rule.category is not None and rule.category not in known:
                        raise ValueError(
                            f"{src}.{field}.{label!r}: unknown category {rule.category!r}"
                        )
        if self.weak_category:
            unknown = set(self.weak_category.keywords) - known
            if unknown:
                raise ValueError(f"weak_category uses unknown categories {unknown}")
        return self


class PriorityWeights(_Strict):
    urgency: float
    vulnerability: float
    people: float
    confirmations: float
    waiting: float


class PriorityNormalisation(_Strict):
    max_people: int = Field(gt=0)
    max_confirmations: int = Field(gt=0)
    max_waiting_minutes: float = Field(gt=0)


class PriorityConfig(_Strict):
    weights: PriorityWeights
    normalisation: PriorityNormalisation

    @model_validator(mode="after")
    def _weights_valid(self) -> PriorityConfig:
        values = self.weights.model_dump().values()
        if any(w < 0 for w in values):
            raise ValueError("priority weights must be non-negative")
        if not math.isclose(sum(values), 1.0, abs_tol=1e-6):
            raise ValueError(f"priority weights must sum to 1.0, got {sum(values):.4f}")
        return self


class VehicleType(_Strict):
    graph: Literal["road", "water"]
    capacity: int = Field(gt=0)
    speed_kmph: float = Field(gt=0)


class AllocationConfig(_Strict):
    reoptimize_interval_minutes: float = Field(gt=0)
    solver_time_limit_seconds: float = Field(gt=0)
    drop_penalty_scale: float = Field(ge=0)
    default_service_minutes: float = Field(ge=0)
    vehicle_types: dict[str, VehicleType]


class ScenarioConfig(_Strict):
    n_messages: int = Field(gt=0)
    duration_minutes: float = Field(gt=0)
    teams: dict[str, int]
    flood_zones: list[str]
    seed: int
    n_incidents: int | None = None


class EngineConfig(_Strict):
    """Replay simulator settings (Phase 7)."""

    tail_minutes: float = Field(default=240, ge=0)  # keep serving after the last message
    tick_minutes: float = Field(default=1, gt=0)
    critical_target_minutes: float = Field(default=60, gt=0)
    actionable_threshold: float = Field(default=0.5, ge=0, le=1)
    serve_radius_km: float = Field(default=1.0, gt=0)  # a team at the wrong place helps no one
    solver_seconds: float = Field(default=2.0, gt=0)  # per re-plan inside the simulator
    urgency_encoder: str = "minilm"
    urgency_run: str = "all"
    depots: dict[str, list[str]] = Field(default_factory=dict)  # road teams: place names
    # D48: "osm" puts road teams at real OpenStreetMap services (fire stations, emergency
    # hospitals) nearest the flood zones; "places" uses the named places in ``depots``.
    depot_source: Literal["places", "osm"] = "places"
    depot_amenity: dict[str, str] = Field(default_factory=dict)  # vehicle type -> amenity
    boat_staging: int = Field(default=3, ge=1)  # boats start at the edge of the largest zones


class SimulationConfig(_Strict):
    engine: EngineConfig = Field(default_factory=EngineConfig)
    scenarios: dict[str, ScenarioConfig]


class CityConfig(_Strict):
    """One city in ``configs/cities.yaml`` (D49)."""

    name: str
    state: str
    bbox: tuple[float, float, float, float]  # south, west, north, east
    language: str
    aliases: bool = False
    flood_note: str = ""
    flood_water: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_bbox(self) -> CityConfig:
        s, w, n, e = self.bbox
        if not (s < n and w < e):
            raise ValueError(f"bbox {self.bbox} must be south, west, north, east")
        return self

    @property
    def centre(self) -> tuple[float, float]:
        s, w, n, e = self.bbox
        return (s + n) / 2, (w + e) / 2

    def contains(self, lat: float, lon: float) -> bool:
        s, w, n, e = self.bbox
        return s <= lat <= n and w <= lon <= e


class EnvSettings(BaseSettings):
    """Secrets and machine-specific values from environment variables / ``.env``."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_file_encoding="utf-8")

    hf_token: str | None = None
    telegram_bot_token: str | None = None
    database_url: str = "sqlite:///data/crisislink.db"
    redis_url: str | None = None
    crisislink_log_level: str | None = None


class Config(BaseModel):
    """Everything CrisisLink needs, loaded once."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    root: Path
    app: AppConfig
    priority: PriorityConfig
    allocation: AllocationConfig
    simulation: SimulationConfig
    label_mapping: LabelMappingConfig
    env: EnvSettings
    cities: dict[str, CityConfig] = Field(default_factory=dict)

    def city(self, key: str) -> CityConfig:
        """A city from ``configs/cities.yaml``; unknown keys list the known ones."""
        if key not in self.cities:
            raise ValueError(f"unknown city {key!r}; known: {sorted(self.cities)}")
        return self.cities[key]

    def path(self, name: Literal["data", "models", "logs", "results"]) -> Path:
        """Absolute path of a configured folder, e.g. ``cfg.path("data")``."""
        rel = getattr(self.app.paths, f"{name}_dir")
        return (self.root / rel).resolve()

    def validate_scenarios(self) -> None:
        """Check that scenario team types exist in ``allocation.vehicle_types``."""
        known = set(self.allocation.vehicle_types)
        for name, sc in self.simulation.scenarios.items():
            unknown = set(sc.teams) - known
            if unknown:
                raise ValueError(f"scenario {name!r} uses unknown vehicle types {unknown}")


# --------------------------------------------------------------------------- loading


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (override wins)."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing config file: {path}")
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def load_config(root: Path | None = None) -> Config:
    """Load and validate all configuration files.

    Args:
        root: project root; discovered automatically when ``None``.

    Raises:
        FileNotFoundError: a required YAML file is missing.
        pydantic.ValidationError / ValueError: a value is invalid.
    """
    root = (root or find_project_root()).resolve()
    cfg_dir = root / "configs"

    app_raw = _read_yaml(cfg_dir / "default.yaml")
    local = cfg_dir / "local.yaml"
    if local.is_file():
        app_raw = deep_merge(app_raw, _read_yaml(local))

    env = EnvSettings(_env_file=root / ".env")  # type: ignore[call-arg]
    if env.crisislink_log_level:
        app_raw.setdefault("logging", {})["level"] = env.crisislink_log_level

    cfg = Config(
        root=root,
        app=AppConfig.model_validate(app_raw),
        priority=PriorityConfig.model_validate(_read_yaml(cfg_dir / "priority.yaml")),
        allocation=AllocationConfig.model_validate(_read_yaml(cfg_dir / "allocation.yaml")),
        simulation=SimulationConfig.model_validate(_read_yaml(cfg_dir / "simulation.yaml")),
        label_mapping=LabelMappingConfig.model_validate(_read_yaml(cfg_dir / "label_mapping.yaml")),
        env=env,
        cities={
            k: CityConfig.model_validate(v)
            for k, v in _read_yaml(cfg_dir / "cities.yaml").get("cities", {}).items()
        },
    )
    cfg.validate_scenarios()
    return cfg


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Cached :func:`load_config` for application code. Tests should call ``load_config``."""
    return load_config()
