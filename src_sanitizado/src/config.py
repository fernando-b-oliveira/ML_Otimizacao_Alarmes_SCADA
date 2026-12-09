"""Configurações do Pipeline de ML & Otimização de Alarmes SCADA (Versão Portfólio Sanitizada)."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DADOS_DIR = BASE_DIR / "dados_exemplo"
SAIDA_DIR = BASE_DIR / "saida"

ESTACAO_LABORATORIO = "ESTACAO_LABORATORIO_TESTE"

ESTACOES_INTERIOR = {
    "Estacao_Industrial_01",
    "Estacao_Industrial_02",
    "Estacao_Distribuicao_03",
}

MAPA_ALIASES_ESTACOES = {
    "Estacao_Industrial_01": ["ESTACAO_IND_01", "IND_01"],
    "Estacao_Industrial_02": ["ESTACAO_IND_02", "IND_02"],
    "Estacao_Comercial_01": ["ESTACAO_COM_01", "COM_01"],
    "Estacao_Hospital_Demo": ["HOSPITAL_DEMO"],
}
