"""Pruebas de S8-T4: la app lista para Render (puerto, descarga de modelos, errores claros, requisitos sin torch, render.yaml)."""
import sys
from pathlib import Path

import pytest
import yaml

from app import app as app_modulo
from app import comun, modelos_hf
from src import predictores, servicio

RAIZ = Path(__file__).resolve().parents[1]


# --- arranque: host y puerto
def test_sin_port_el_arranque_local_no_cambia():
    assert app_modulo.opciones_lanzamiento({}) == {}


def test_port_define_host_y_puerto_de_render():
    assert app_modulo.opciones_lanzamiento({"PORT": "10000"}) == {"server_name": "0.0.0.0", "server_port": 10000}


def test_port_invalido_da_un_error_claro():
    with pytest.raises(ValueError, match="PORT"):
        app_modulo.opciones_lanzamiento({"PORT": "abc"})


def test_opciones_leen_el_entorno_real(monkeypatch):
    monkeypatch.setenv("PORT", "8123")
    assert app_modulo.opciones_lanzamiento()["server_port"] == 8123
    monkeypatch.delenv("PORT")
    assert app_modulo.opciones_lanzamiento() == {}


# --- descarga de modelos
@pytest.fixture
def sin_modelos(tmp_path, monkeypatch):
    rutas = {"evaluacion": tmp_path / "models" / "lgbm_final.joblib", "produccion": tmp_path / "models" / "prod" / "lgbm.joblib"}
    monkeypatch.setattr(modelos_hf, "RUTAS_MODELO", rutas)
    return tmp_path / "models"


def test_sin_hf_token_el_error_lo_dice(sin_modelos, monkeypatch):
    import huggingface_hub
    monkeypatch.delenv("HF_TOKEN", raising=False)

    def falla(**kw):
        raise OSError("sin acceso")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", falla)
    with pytest.raises(modelos_hf.ErrorModelos, match="HF_TOKEN"):
        modelos_hf.asegurar_modelos()


def test_si_falla_la_descarga_la_app_muestra_el_error_y_no_se_cae(sin_modelos, monkeypatch, capsys):
    import huggingface_hub
    monkeypatch.setenv("HF_TOKEN", "token-de-prueba-no-real")

    def falla(**kw):
        raise ConnectionError("sin red")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", falla)
    demo = app_modulo.construir_demo()                     # no lanza: devuelve la página de error
    assert demo is not None
    err = capsys.readouterr().err
    assert "No se pudo descargar" in err and "token-de-prueba-no-real" not in err


def test_descarga_a_models_y_omite_las_redes_sin_torch(sin_modelos, monkeypatch):
    import huggingface_hub
    pedidos = []

    def falso(repo_id, filename, local_dir, token):
        pedidos.append(filename)
        destino = Path(local_dir) / filename
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(b"x")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", falso)
    monkeypatch.setattr(modelos_hf, "find_spec", lambda nombre: None)
    assert modelos_hf.asegurar_modelos() == ["evaluacion", "produccion"]
    assert pedidos[:2] == ["lgbm_final.joblib", "prod/lgbm.joblib"] and "prod/lgbm_sin_lags.joblib" in pedidos
    assert not any(p.startswith("dl/") for p in pedidos)
    assert (sin_modelos / "prod" / "lgbm.joblib").exists()


# --- sin torch: aviso amable
def test_aviso_amable_sin_torch(monkeypatch):
    monkeypatch.setattr(predictores, "find_spec", lambda nombre: None)
    aviso = comun.aviso_despliegue_ligero()
    assert "solo está LightGBM" in aviso and "0.3103" in aviso
    from app.pestanas import reproducir
    assert aviso in reproducir.texto_no_disponibles()
    assert servicio.predictores_disponibles("produccion") == ["lgbm"] or "lgbm" in servicio.predictores_disponibles("produccion")


def test_sin_aviso_si_estan_todos(monkeypatch):
    monkeypatch.setattr(servicio, "motivos_no_disponibles", lambda uso="evaluacion": {})
    assert comun.aviso_despliegue_ligero() == ""


# --- archivos de despliegue
def test_requirements_render_no_trae_torch_ni_chronos():
    lineas = [l.split("#")[0].strip().lower() for l in (RAIZ / "requirements-render.txt").read_text(encoding="utf-8").splitlines()]
    paquetes = [l.split("==")[0] for l in lineas if l and not l.startswith("-")]
    assert {"gradio", "lightgbm", "scikit-learn", "huggingface_hub"} <= set(paquetes)
    assert not {"torch", "chronos-forecasting", "xgboost", "mlflow", "shap", "umap-learn", "sentence-transformers"} & set(paquetes)
    assert not any(l.startswith("--extra-index-url") for l in lineas)


def test_versiones_de_render_coinciden_con_las_del_proyecto():
    def fijadas(ruta):
        return {l.split("==")[0].strip().lower(): l.split("==")[1].split("#")[0].strip()
                for l in (RAIZ / ruta).read_text(encoding="utf-8").splitlines() if "==" in l and not l.lstrip().startswith("#")}
    base, render = fijadas("requirements.txt"), fijadas("requirements-render.txt")
    assert render and all(base[k] == v for k, v in render.items())


def test_render_yaml():
    cfg = yaml.safe_load((RAIZ / "render.yaml").read_text(encoding="utf-8"))
    (web,) = cfg["services"]
    assert web["type"] == "web" and web["runtime"] == "python" and web["plan"] == "free" and web["branch"] == "main"
    assert "requirements-render.txt" in web["buildCommand"] and web["startCommand"] == "python app/app.py"
    variables = {v["key"]: v for v in web["envVars"]}
    assert variables["HF_TOKEN"]["sync"] is False and "value" not in variables["HF_TOKEN"]
    version = (RAIZ / "requirements.txt").read_text(encoding="utf-8").split("Python ")[1].split(" ")[0]
    assert variables["PYTHON_VERSION"]["value"] == version
