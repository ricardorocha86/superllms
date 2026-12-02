from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from streamlit.testing.v1 import AppTest

from modelos import df_modelos, obter_tarifas


PAGE = Path(__file__).resolve().parents[1] / "pages" / "llms.py"


def botao(at, label):
    return next(item for item in at.button if item.label == label)


def laboratorio():
    at = AppTest.from_file(str(PAGE), default_timeout=30)
    at.secrets["OPENAI_API_KEY"] = "chave-de-teste"
    return at.run()


def test_selecao_global_e_por_empresa():
    at = laboratorio()
    assert not at.exception
    titulos = [item.value for item in at.subheader]
    assert titulos[:2] == ["01 · Selecione os modelos", "02 · Escreva o prompt"]
    geral = "lab_marcar_todos"
    empresa = "lab_grupo_OpenAI"
    uid = "OpenAI::gpt-6-luna"
    individual = f"lab_modelo_{uid}"
    modelo = df_modelos[df_modelos["empresa"].eq("OpenAI")]["uid"].tolist()
    selecionados = lambda: set(at.session_state["uids_modelos_selecionados"])

    at.checkbox(key=geral).check().run()
    assert not at.exception and selecionados() == set(df_modelos["uid"])
    assert at.checkbox(key=empresa).value
    at.checkbox(key=empresa).uncheck().run()
    assert not at.exception and not at.checkbox(key=geral).value
    assert selecionados() == set(df_modelos["uid"]) - set(modelo)
    at.checkbox(key=empresa).check().run()
    assert at.checkbox(key=geral).value
    at.checkbox(key=individual).uncheck().run()
    assert not at.checkbox(key=empresa).value and not at.checkbox(key=geral).value
    botao(at, "Desmarcar todos").click().run()
    assert not at.exception and not selecionados()
    assert botao(at, "Testar modelos selecionados").disabled
    at.checkbox(key=individual).check().run()
    at.text_area(key="lab_prompt").input("Compare estes modelos.").run()
    assert not at.exception and selecionados() == {uid}
    assert not botao(at, "Testar modelos selecionados").disabled


def test_envia_o_mesmo_prompt_a_dois_modelos_e_mostra_resultados():
    at = laboratorio()
    uids = ["OpenAI::gpt-6-luna", "OpenAI::gpt-6.2-sol"]
    botao(at, "Desmarcar todos").click().run()
    for uid in uids:
        at.checkbox(key=f"lab_modelo_{uid}").check()
    at.run()
    at.text_area(key="lab_prompt").input("Explique um p-valor.").run()
    resposta = SimpleNamespace(output_text="Resposta simulada.",
                              usage=SimpleNamespace(input_tokens=17, output_tokens=5))
    gerar = AsyncMock(return_value=resposta)
    fechar = AsyncMock()
    with patch("openai.AsyncOpenAI", return_value=SimpleNamespace(
        responses=SimpleNamespace(create=gerar), close=fechar,
    )):
        botao(at, "Testar modelos selecionados").click().run()
    assert not at.exception
    assert {call.kwargs["model"] for call in gerar.await_args_list} == {"gpt-6-luna", "gpt-6.2-sol"}
    prompts = {call.kwargs["input"] for call in gerar.await_args_list}
    assert len(prompts) == 1 and "Explique um p-valor." in next(iter(prompts))
    assert any("2/2 modelo(s) com sucesso" in item.value for item in at.caption)


def test_catalogo_distingue_identidade_e_tarifa_por_provedor():
    assert df_modelos["uid"].is_unique
    assert obter_tarifas("OpenAI", "gpt-6-luna") == ("$0.10", "$0.50")
    assert obter_tarifas("OpenAI", "gpt-5.6-sol") == ("$5.00", "$30.00")
    assert obter_tarifas("provedor-incorreto", "gpt-6-luna") is None
