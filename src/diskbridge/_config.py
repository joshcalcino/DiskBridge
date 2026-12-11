from __future__ import annotations

from pathlib import Path
import tomllib
from typing import Any, MutableMapping, Tuple, Union

CONFIG_FILE = Path(__file__).parent / "config.toml"

_config_cache: MutableMapping[str, Any] | None = None


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base, returning a new dict."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def read_config(filename: Union[str, Path, None] = None) -> MutableMapping[str, Any]:
    """Read a TOML configuration file.

    Parameters
    ----------
    filename : str or pathlib.Path, optional
        Path to a TOML config file. If ``None``, reads the package's bundled
        ``config.toml``.

    Returns
    -------
    dict
        Parsed configuration mapping.
    """
    path = CONFIG_FILE if filename is None else Path(filename)
    with path.open("rb") as handle:
        return tomllib.load(handle)


def get_config() -> MutableMapping[str, Any]:
    """Return the cached default configuration, loading it on first call."""
    global _config_cache
    if _config_cache is None:
        _config_cache = read_config(CONFIG_FILE)
    return _config_cache


def resolve_model_config(
    config_path: Tuple[str, ...],
    overrides: Union[dict, None] = None,
    config_file: Union[str, Path, None] = None,
) -> dict:
    """Resolve model configuration from TOML file with optional overrides.
    
    Parameters
    ----------
    config_path : tuple of str
        Path to the configuration section (e.g., ('chemistry', 'gow17'))
    overrides : dict, optional
        User-provided overrides to merge with defaults
    config_file : str or Path, optional
        Path to config file (default: package config.toml)
        
    Returns
    -------
    dict
        Merged configuration dictionary (still contains string values)
        
    Examples
    --------
    >>> cfg = resolve_model_config(("chemistry", "gow17"), overrides={"b_kms": 0.5})
    """
    if config_file is None:
        config = get_config()
    else:
        config = read_config(config_file)
    
    section = config
    for key in config_path:
        section = section.get(key, {})
    
    if overrides is None:
        return dict(section)
    
    return _deep_merge(dict(section), overrides)
