"""Pruebas del asistente RAG (S7-T5). Sin red ni clave: el cliente de Anthropic se reemplaza por uno falso."""
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from src.rag import asistente, buscar, corpus


@pytest.fixture(autouse=True)
def _sin_clave_ni_estado(monkeypatch):
    for v in ("ANTHROPIC_API_KEY", "ASISTENTE_PROVEEDOR", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
              "AWS_BEARER_TOKEN_BEDROCK", "AWS_REGION", "BEDROCK_MODELO"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(asistente, "LIMITADOR", asistente.Limitador())
    monkeypatch.setattr(asistente, "_cliente", None)
    monkeypatch.setattr(asistente, "_cliente_proveedor", None)


def _falso(respuesta=None, error=None, parada="end_turn", espiar=None):
    class Mensajes:
        def create(self, **kw):
            if espiar is not None:
                espiar.update(kw)
            if error:
                raise error
            return respuesta or SimpleNamespace(stop_reason=parada, content=[SimpleNamespace(type="thinking", thinking="..."), SimpleNamespace(type="text", text="Respuesta de prueba [Ficha 34].")])
    return SimpleNamespace(messages=Mensajes())


def _con_clave(monkeypatch, cliente):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "clave-de-prueba")
    monkeypatch.setattr(asistente, "_obtener_cliente", lambda: cliente)


def test_corpus_tiene_fichas_1_a_35_y_las_cuatro_fuentes():
    frs = corpus.cargar_corpus()
    fichas = {int(f["id"].split("-")[1]) for f in frs if f["id"].startswith("ficha-")}
    assert fichas == set(range(1, 36))
    esperadas = {v for v in corpus.FUENTES.values() if (corpus.RAIZ / v).exists()}
    assert {f["fuente"] for f in frs} == esperadas
    assert all(f["titulo"] and f["texto"] and f["id"] for f in frs) and len({f["id"] for f in frs}) == len(frs)
    assert max(len(f["texto"]) for f in frs) <= 3000


@pytest.mark.parametrize("pregunta,ficha", [("por qué el ensamble no está en producción", "ficha-34"),
                                            ("monitoreo PSI umbral de reentrenamiento", "ficha-33"),
                                            ("Chronos-2 sin reentrenar", "ficha-29")])
def test_buscar_encuentra_la_ficha_esperada(pregunta, ficha):
    ids = [r["id"].split("-p")[0] for r in buscar.buscar(pregunta, 5, excluir_fuentes=(corpus.FUENTES["preguntas"],))]
    assert ficha in ids


def test_buscar_devuelve_puntajes_ordenados_y_vacio_sin_coincidencias():
    r = buscar.buscar("ensamble de LightGBM", 5)
    assert 0 < len(r) <= 5 and all("puntaje" in x for x in r) and [x["puntaje"] for x in r] == sorted((x["puntaje"] for x in r), reverse=True)
    assert buscar.buscar("zzzxxyy qqqwwv", 5) == []


def test_normalizar_quita_tildes_stopwords_y_plurales():
    assert buscar.normalizar("¿Por qué las Fichas están ÚTILES?") == ["ficha", "util"]


def test_sin_clave_modo_solo_busqueda():
    r = asistente.responder("¿Por qué el ensamble no está en producción?")
    assert r["modo"] == "solo_busqueda" and r["fragmentos"] and "Ficha 34" in r["respuesta"]


def test_con_cliente_falso_modo_claude_y_texto_de_los_bloques_text(monkeypatch):
    visto = {}
    _con_clave(monkeypatch, _falso(espiar=visto))
    r = asistente.responder("¿Por qué el ensamble no está en producción?", historial=[("p1", "r1"), ("p2", "r2"), ("p3", "r3"), ("p4", "r4")])
    assert r["modo"] == "claude" and r["respuesta"] == "Respuesta de prueba [Ficha 34]." and r["fragmentos"]
    assert visto["model"] == "claude-haiku-5-5" and visto["output_config"] == {"effort": "low"}
    assert not {"temperature", "top_p", "top_k", "thinking"} & set(visto)
    assert visto["system"][0]["cache_control"] == {"type": "ephemeral"}
    msgs = visto["messages"]
    assert len(msgs) == 7 and msgs[0]["content"] == "p2" and msgs[-1]["role"] == "user"      # 3 turnos previos + el actual
    assert "<fragmento " in msgs[-1]["content"] and msgs[-1]["content"].rstrip().endswith("producción?")


def _resp_http(status):
    return httpx.Response(status, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))


@pytest.mark.parametrize("error,texto", [
    (anthropic.AuthenticationError("x", response=_resp_http(401), body=None), "no es válida"),
    (anthropic.RateLimitError("x", response=_resp_http(429), body=None), "limitando"),
    (anthropic.InternalServerError("x", response=_resp_http(500), body=None), "error (500)"),
    (anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com")), "conectar"),
    (RuntimeError("inesperado"), "RuntimeError"),
])
def test_errores_de_la_api_caen_a_solo_busqueda(monkeypatch, error, texto):
    _con_clave(monkeypatch, _falso(error=error))
    r = asistente.responder("¿Cómo funciona el monitoreo?")
    assert r["modo"] == "solo_busqueda" and texto in r["respuesta"] and r["fragmentos"]


def test_refusal_y_max_tokens(monkeypatch):
    _con_clave(monkeypatch, _falso(parada="refusal"))
    r = asistente.responder("¿Cómo funciona el monitoreo?")
    assert r["modo"] == "solo_busqueda" and r["fragmentos"]
    _con_clave(monkeypatch, _falso(parada="max_tokens"))
    r = asistente.responder("¿Cómo funciona el monitoreo?")
    assert r["modo"] == "claude" and "se cortó" in r["respuesta"]


def test_limite_de_longitud_de_la_pregunta(monkeypatch):
    _con_clave(monkeypatch, _falso(error=AssertionError("no debe llamar a la API")))
    r = asistente.responder("a" * (asistente.MAX_PREGUNTA + 1))
    assert r["modo"] == "solo_busqueda" and r["fragmentos"] == [] and "máximo" in r["respuesta"]
    assert asistente.responder("   ")["fragmentos"] == []


def test_limites_de_sesion_y_de_tasa(monkeypatch):
    t = [0.0]
    lim = asistente.Limitador(max_sesion=2, max_global=3, ventana_s=60, reloj=lambda: t[0])
    assert lim.permitir("a")[0] and lim.permitir("a")[0]
    ok, motivo = lim.permitir("a")
    assert not ok and "sesión" in motivo
    assert lim.permitir("b")[0]
    ok, motivo = lim.permitir("c")
    assert not ok and "minuto" in motivo
    t[0] = 61.0
    assert lim.permitir("c")[0]
    # integrado en responder: al pasarse, modo solo búsqueda con aviso y sin llamar a la API
    _con_clave(monkeypatch, _falso())
    lim2 = asistente.Limitador(max_sesion=1)
    assert asistente.responder("¿Cómo funciona el monitoreo?", sesion="s", limitador=lim2)["modo"] == "claude"
    r = asistente.responder("¿Cómo funciona el monitoreo?", sesion="s", limitador=lim2)
    assert r["modo"] == "solo_busqueda" and "límite" in r["respuesta"]


def _aws(monkeypatch, cliente=None, **extra):
    """Credenciales AWS simuladas; el constructor de AnthropicBedrockMantle devuelve ``cliente`` y guarda sus argumentos."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAPRUEBA")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secreto-de-prueba")
    for k, v in extra.items():
        monkeypatch.setenv(k, v)
    args = {}

    def constructor(**kw):
        args.update(kw)
        return cliente or _falso()
    monkeypatch.setattr(anthropic, "AnthropicBedrockMantle", constructor)
    return args


@pytest.mark.parametrize("entorno,esperado", [
    ({}, None),
    ({"ANTHROPIC_API_KEY": "k"}, "anthropic"),
    ({"AWS_ACCESS_KEY_ID": "a", "AWS_SECRET_ACCESS_KEY": "b"}, "bedrock"),
    ({"AWS_ACCESS_KEY_ID": "a"}, None),                                                   # par incompleto
    ({"AWS_BEARER_TOKEN_BEDROCK": "t"}, "bedrock"),
    ({"ANTHROPIC_API_KEY": "k", "AWS_ACCESS_KEY_ID": "a", "AWS_SECRET_ACCESS_KEY": "b"}, "anthropic"),   # prioridad
    ({"ASISTENTE_PROVEEDOR": "bedrock", "ANTHROPIC_API_KEY": "k", "AWS_ACCESS_KEY_ID": "a", "AWS_SECRET_ACCESS_KEY": "b"}, "bedrock"),
    ({"ASISTENTE_PROVEEDOR": "anthropic", "AWS_ACCESS_KEY_ID": "a", "AWS_SECRET_ACCESS_KEY": "b"}, None),   # elegido sin su clave
    ({"ASISTENTE_PROVEEDOR": "ninguno", "ANTHROPIC_API_KEY": "k"}, None),
    ({"ASISTENTE_PROVEEDOR": "otro", "ANTHROPIC_API_KEY": "k"}, "anthropic"),              # valor desconocido: automático
])
def test_seleccion_de_proveedor(monkeypatch, entorno, esperado):
    for k, v in entorno.items():
        monkeypatch.setenv(k, v)
    assert asistente.proveedor_activo() == esperado


def test_bedrock_modo_claude_con_modelo_region_y_llamada_por_defecto(monkeypatch):
    visto = {}
    args = _aws(monkeypatch, _falso(espiar=visto))
    r = asistente.responder("¿Por qué el ensamble no está en producción?")
    assert r["modo"] == "claude" and r["proveedor"] == "bedrock" and r["respuesta"] == "Respuesta de prueba [Ficha 34]."
    assert visto["model"] == "anthropic.claude-haiku-5-5" and visto["max_tokens"] == 1024 and visto["output_config"] == {"effort": "low"}
    assert not {"temperature", "top_p", "top_k", "thinking"} & set(visto) and visto["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert args["aws_region"] == "us-east-1" and args["aws_access_key"] == "AKIAPRUEBA" and "api_key" not in args


def test_bedrock_modelo_y_region_configurables_y_bearer_token(monkeypatch):
    visto = {}
    args = _aws(monkeypatch, _falso(espiar=visto), BEDROCK_MODELO="global.anthropic.claude-haiku-5-5", AWS_REGION="us-west-2")
    assert asistente.responder("¿Cómo funciona el monitoreo?")["proveedor"] == "bedrock"
    assert visto["model"] == "global.anthropic.claude-haiku-5-5" and args["aws_region"] == "us-west-2"
    # solo con el bearer token (sin par de claves) el SDK recibe api_key
    monkeypatch.delenv("AWS_ACCESS_KEY_ID")
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "token-de-prueba")
    monkeypatch.setattr(asistente, "_cliente", None)
    args.clear()
    assert asistente.responder("¿Cómo funciona el monitoreo?")["modo"] == "claude"
    assert args["api_key"] == "token-de-prueba" and "aws_access_key" not in args


def test_anthropic_sigue_igual_y_no_toca_bedrock(monkeypatch):
    visto = {}
    monkeypatch.setattr(anthropic, "AnthropicBedrockMantle", lambda **kw: pytest.fail("no debe crear el cliente de Bedrock"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "clave-de-prueba")
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: _falso(espiar=visto))
    r = asistente.responder("¿Cómo funciona el monitoreo?")
    assert r["modo"] == "claude" and r["proveedor"] == "anthropic" and visto["model"] == "claude-haiku-5-5"


@pytest.mark.parametrize("error", [
    RuntimeError("Could not resolve AWS credentials from session"),
    ValueError("`aws_access_key` was provided without `aws_secret_key`."),
    type("NoCredentialsError", (Exception,), {"__module__": "botocore.exceptions"})("Unable to locate credentials"),
    anthropic.PermissionDeniedError("x", response=_resp_http(403), body=None),
    anthropic.AuthenticationError("x", response=_resp_http(401), body=None),
])
def test_bedrock_error_de_credenciales_cae_a_solo_busqueda(monkeypatch, error):
    _aws(monkeypatch, _falso(error=error))
    r = asistente.responder("¿Cómo funciona el monitoreo?")
    assert r["modo"] == "solo_busqueda" and r["proveedor"] == "bedrock" and r["fragmentos"]
    assert "las credenciales de AWS no son válidas o no tienen permiso bedrock:InvokeModel" in r["respuesta"]


def test_bedrock_error_al_crear_el_cliente_y_pista_del_perfil_de_inferencia(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "a")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "b")
    monkeypatch.setattr(anthropic, "AnthropicBedrockMantle", lambda **kw: (_ for _ in ()).throw(ModuleNotFoundError("boto3")))
    r = asistente.responder("¿Cómo funciona el monitoreo?")
    assert r["modo"] == "solo_busqueda" and "ModuleNotFoundError" in r["respuesta"]
    monkeypatch.setattr(asistente, "_cliente", None)
    _aws(monkeypatch, _falso(error=anthropic.BadRequestError("x", response=_resp_http(400), body=None)))
    r = asistente.responder("¿Cómo funciona el monitoreo?")
    assert r["modo"] == "solo_busqueda" and "error (400)" in r["respuesta"] and "us.anthropic.claude-haiku-5-5" in r["respuesta"]


def test_sin_variables_no_hay_proveedor_y_el_indicador_de_la_pestana_nombra_el_proveedor():
    from app.pestanas import asistente as pestana
    r = asistente.responder("¿Cómo funciona el monitoreo?")
    assert r["modo"] == "solo_busqueda" and r["proveedor"] is None and "Amazon Bedrock" in r["respuesta"]
    assert "(Amazon Bedrock)" in pestana.texto_modo("claude", "bedrock") and "(API de Anthropic)" in pestana.texto_modo("claude", "anthropic")
    assert "solo búsqueda" in pestana.texto_modo("solo_busqueda", None)


def test_la_app_se_construye_con_la_pestana_asistente():
    from app import app as app_mod
    from app.pestanas import asistente as pestana
    assert ("Asistente", pestana) in app_mod.PESTANAS and app_mod.PESTANAS[-1][0] == "Asistente"
    assert len(pestana.EJEMPLOS) == 6 and all(e.startswith("¿") for e in pestana.EJEMPLOS)
    r = pestana.preguntar("¿Por qué el ensamble no está en producción?")
    assert r["modo"] == "solo_busqueda" and "solo búsqueda" in r["modo_texto"] and "Ficha 34" in r["fragmentos_md"]
    import gradio as gr
    with gr.Blocks():
        pestana.construir()
