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


def test_catalogo_e_selecao_com_filtros():
    at = laboratorio()
    assert not at.exception
    seletor = "seletor_modelos_fabricantes"
    iniciais = at.multiselect(key=seletor).value
    assert iniciais
    assert botao(at, "Testar modelos selecionados").disabled
    at.text_area(key="lab_prompt").input("Compare estes modelos.").run()
    at.text_input(key="lab_busca").input("nenhum-modelo-com-este-nome-123").run()
    assert not at.exception
    assert at.multiselect(key=seletor).value == iniciais
    assert any("Nenhum modelo encontrado" in item.value for item in at.info)
    botao(at, "Limpar seleção").click().run()
    assert not at.multiselect(key=seletor).value
    assert botao(at, "Testar modelos selecionados").disabled
    uid = "OpenAI::gpt-6-luna"
    at.text_input(key="lab_busca").input("gpt-6-luna").run()
    at.button(key=f"lab_alternar_{uid}").click().run()
    assert at.multiselect(key=seletor).value == [uid]
    assert not botao(at, "Testar modelos selecionados").disabled
    at.button(key=f"lab_alternar_{uid}").click().run()
    assert not at.exception and not at.multiselect(key=seletor).value


def test_envia_o_mesmo_prompt_a_dois_modelos_e_mostra_resultados():
    at = laboratorio()
    uids = ["OpenAI::gpt-6-luna", "OpenAI::gpt-6.2-sol"]
    at.multiselect(key="seletor_modelos_fabricantes").set_value(uids).run()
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
