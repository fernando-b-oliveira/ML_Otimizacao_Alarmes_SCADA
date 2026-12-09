"""Análise climática por estação do ano (estacao_meteorologica + Chuva) e comparativo Largura Maior vs. Largura Menor."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.recalibracao_limites import (
    _eh_finito,
    _estimar_nucleo_operacional_gmm,
    _formatar_histerese_atraso,
    _simular_par_contrafactual,
    _validar_invariantes_fisicos,
)


ESTACOES_ANO_ORDEM = [
    "1 - Verão (Dez–Mar)",
    "2 - Outono (Mar–Jun)",
    "3 - Inverno (Jun–Set)",
    "4 - Primavera (Set–Dez)",
]

ROTULO_CURTO_ESTACAO = {
    "1 - Verão (Dez–Mar)": "Verão",
    "2 - Outono (Mar–Jun)": "Outono",
    "3 - Inverno (Jun–Set)": "Inverno",
    "4 - Primavera (Set–Dez)": "Primavera",
}


def classificar_estacao_ano(dt: pd.Timestamp) -> str:
    """Classifica timestamp no calendário sazonal astronômico do Hemisfério Sul."""
    if pd.isna(dt):
        return ESTACOES_ANO_ORDEM[0]
    md = int(dt.month) * 100 + int(dt.day)
    if md < 320 or md >= 1221:
        return ESTACOES_ANO_ORDEM[0]
    if md < 621:
        return ESTACOES_ANO_ORDEM[1]
    if md < 923:
        return ESTACOES_ANO_ORDEM[2]
    return ESTACOES_ANO_ORDEM[3]


def _serie_estacao_ano(s_dt: pd.Series) -> pd.Series:
    dt = pd.to_datetime(s_dt, errors="coerce")
    md = dt.dt.month * 100 + dt.dt.day
    conds = [
        (md < 320) | (md >= 1221),
        (md >= 320) & (md < 621),
        (md >= 621) & (md < 923),
    ]
    return pd.Series(
        np.select(conds, ESTACOES_ANO_ORDEM[:3], default=ESTACOES_ANO_ORDEM[3]),
        index=s_dt.index,
    )


def _r2(v: object, casas: int = 2) -> float | None:
    if not _eh_finito(v):
        return None
    return round(float(v), casas)


def gerar_perfil_clima_estacoes_ano(
    df_inmet: pd.DataFrame,
    df_all: pd.DataFrame,
    df_todas_os: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Calcula médias e extremos climáticos/operacionais completos por Estação do Ano (e Chuva vs. Seco)."""
    df_in = df_inmet.copy()
    df_in["Estacao_Ano"] = _serie_estacao_ano(df_in["dt_hora"])
    df_in["Condicao"] = np.where(df_in["precipitacao_mm"].fillna(0.0) > 0.0, "Com Chuva", "Seco")

    cobertura_inmet_mapa = {
        "1 - Verão (Dez–Mar)": "01/01 a 19/03/2026 (INMET UTC-4)",
        "2 - Outono (Mar–Jun)": "20/03 a 20/06/2026 (INMET UTC-4)",
        "3 - Inverno (Jun–Set)": "21/06 a 22/09/2026 (INMET UTC-4)",
        "4 - Primavera (Set–Dez)": "23/09 a 30/09 INMET | Sistema_SCADA até 25/11",
    }

    # 1. Tabela Geral INMET por Estação do Ano
    linhas_geral: list[dict[str, Any]] = []
    for est_ano in ESTACOES_ANO_ORDEM:
        sub = df_in[df_in["Estacao_Ano"] == est_ano]
        t_ar = sub["temp_ar_c"].dropna()
        chuva_pos = sub[sub["precipitacao_mm"].fillna(0.0) > 0.0]
        t_min_chuva = float(chuva_pos["temp_ar_c"].min()) if not chuva_pos.empty and chuva_pos["temp_ar_c"].notna().any() else None

        resumo_op = {
            "1 - Verão (Dez–Mar)": (
                "Alta umidade (mediana elevada) e chuva intensa (pico 55,2 mm/h); calor moderado a forte até 34,0 °C "
                "com radiação solar máxima anual (4.022 kJ/m²). Risco de sobrecarga solar diurna em Temperatura e 12 Vcc + piscadas AC."
            ),
            "2 - Outono (Mar–Jun)": (
                "Transição quente -> frio acentuado: registra a menor temperatura seca da série (7,9 °C em 11/05) e frente fria chuvosa "
                "até 9,6 °C (P05 chuva=10,3 °C). Requer piso frio <= 8 °C para evitar falso alarme térmico em maio/junho."
            ),
            "3 - Inverno (Jun–Set)": (
                "Dualidade extrema: frentes frias chuvosas derrubam o ar para 8,3–8,7 °C (23–24/06 com chuva 9,8 mm/h e umidade 91–93%), "
                "enquanto setembro seco atinge 34,9 °C e umidade mínima de 12%. Maior amplitude térmica do ano (26,6 °C)."
            ),
            "4 - Primavera (Set–Dez)": (
                "No recorte INMET disponível (23–30/09), calor seco extremo até 37,2 °C (P95=35,8 °C, sem chuva nessas 188h); "
                "histórico Sistema_SCADA segue até 25/11 com 235 eventos térmicos até 48,8 °C em estações de campo."
            ),
        }[est_ano]

        linhas_geral.append(
            {
                "Estacao_Ano": est_ano,
                "Cobertura_INMET": cobertura_inmet_mapa[est_ano],
                "Horas_INMET": int(len(sub)),
                "Temp_Ar_Media_C": _r2(t_ar.mean()),
                "Temp_Ar_Mediana_C": _r2(t_ar.median()),
                "Temp_Ar_Min_C": _r2(t_ar.min()),
                "Temp_Ar_P05_C": _r2(np.percentile(t_ar, 5)) if len(t_ar) else None,
                "Temp_Ar_P95_C": _r2(np.percentile(t_ar, 95)) if len(t_ar) else None,
                "Temp_Ar_Max_C": _r2(t_ar.max()),
                "Orvalho_Media_C": _r2(sub["temp_orvalho_c"].mean()) if "temp_orvalho_c" in sub.columns else None,
                "Umidade_Media_Pct": _r2(sub["umidade_rel_pct"].mean(), 1),
                "Umidade_Min_Pct": _r2(sub["umidade_rel_pct"].min(), 1),
                "Radiacao_Media_Kj": _r2(sub["radiacao_kj_m2"].mean(), 1),
                "Radiacao_Max_Kj": _r2(sub["radiacao_kj_m2"].max(), 1),
                "Vento_Medio_ms": _r2(sub["vento_vel_ms"].mean()),
                "Rajada_Max_ms": _r2(sub["vento_rajada_ms"].max()) if "vento_rajada_ms" in sub.columns else None,
                "Pressao_Atm_Media_mB": _r2(sub["pressao_atm_mb"].mean(), 1) if "pressao_atm_mb" in sub.columns else None,
                "Chuva_Total_mm": _r2(sub["precipitacao_mm"].fillna(0.0).sum(), 1),
                "Horas_Com_Chuva": int((sub["precipitacao_mm"].fillna(0.0) > 0.0).sum()),
                "Chuva_Max_Hora_mm": _r2(sub["precipitacao_mm"].max(), 1),
                "Temp_Min_Chovendo_C": _r2(t_min_chuva, 1),
                "Resumo_Climatico_Operacional": resumo_op,
            }
        )

    # Linha consolidada anual estacao_meteorologica
    t_all = df_in["temp_ar_c"].dropna()
    ch_all = df_in[df_in["precipitacao_mm"].fillna(0.0) > 0.0]
    linhas_geral.append(
        {
            "Estacao_Ano": "TOTAL / MÉDIA ANUAL (Jan–Set INMET)",
            "Cobertura_INMET": "01/01/2026 a 30/09/2026 (6.552 horas UTC-4)",
            "Horas_INMET": int(len(df_in)),
            "Temp_Ar_Media_C": _r2(t_all.mean()),
            "Temp_Ar_Mediana_C": _r2(t_all.median()),
            "Temp_Ar_Min_C": _r2(t_all.min()),
            "Temp_Ar_P05_C": _r2(np.percentile(t_all, 5)) if len(t_all) else None,
            "Temp_Ar_P95_C": _r2(np.percentile(t_all, 95)) if len(t_all) else None,
            "Temp_Ar_Max_C": _r2(t_all.max()),
            "Orvalho_Media_C": _r2(df_in["temp_orvalho_c"].mean()) if "temp_orvalho_c" in df_in.columns else None,
            "Umidade_Media_Pct": _r2(df_in["umidade_rel_pct"].mean(), 1),
            "Umidade_Min_Pct": _r2(df_in["umidade_rel_pct"].min(), 1),
            "Radiacao_Media_Kj": _r2(df_in["radiacao_kj_m2"].mean(), 1),
            "Radiacao_Max_Kj": _r2(df_in["radiacao_kj_m2"].max(), 1),
            "Vento_Medio_ms": _r2(df_in["vento_vel_ms"].mean()),
            "Rajada_Max_ms": _r2(df_in["vento_rajada_ms"].max()) if "vento_rajada_ms" in df_in.columns else None,
            "Pressao_Atm_Media_mB": _r2(df_in["pressao_atm_mb"].mean(), 1) if "pressao_atm_mb" in df_in.columns else None,
            "Chuva_Total_mm": _r2(df_in["precipitacao_mm"].fillna(0.0).sum(), 1),
            "Horas_Com_Chuva": int(len(ch_all)),
            "Chuva_Max_Hora_mm": _r2(df_in["precipitacao_mm"].max(), 1),
            "Temp_Min_Chovendo_C": _r2(ch_all["temp_ar_c"].min(), 1) if not ch_all.empty else None,
            "Resumo_Climatico_Operacional": (
                "Envelope anual de MS: T_ar de 7,9 °C (seco Outono) / 8,3 °C (chuva Inverno) até 37,2 °C (seco Primavera) e "
                "radiação até 4.021,9 kJ/m² (Verão), justificando a comparação Larga Fixa vs. Estreita Sazonal."
            ),
        }
    )
    df_clima_geral = pd.DataFrame(linhas_geral)

    # 2. Recorte Chuva vs. Seco por Estação do Ano
    df_prod = df_all[df_all["eh_lab"] == 0].copy()
    df_prod["Estacao_Ano"] = _serie_estacao_ano(df_prod["dt"])
    df_prod["Condicao"] = np.where(
        df_prod["tem_inmet"] == 0,
        "Sem INMET (Out–Nov)",
        np.where(df_prod["precipitacao_mm"].fillna(0.0) > 0.0, "Com Chuva", "Seco"),
    )

    linhas_chuva: list[dict[str, Any]] = []
    for est_ano in ESTACOES_ANO_ORDEM:
        sub_seco_in = df_in[(df_in["Estacao_Ano"] == est_ano) & (df_in["Condicao"] == "Seco")]
        med_seco = float(sub_seco_in["temp_ar_c"].mean()) if not sub_seco_in.empty else np.nan
        for cond in ("Com Chuva", "Seco"):
            sub_i = df_in[(df_in["Estacao_Ano"] == est_ano) & (df_in["Condicao"] == cond)]
            sub_s = df_prod[(df_prod["Estacao_Ano"] == est_ano) & (df_prod["Condicao"] == cond)]
            t_s = sub_i["temp_ar_c"].dropna()
            ev_temp = int((sub_s["grandeza"] == "Temperatura").sum())
            ev_tens = int((sub_s["grandeza"] == "Tensão/Energia").sum())
            media_atual = float(t_s.mean()) if len(t_s) else np.nan
            delta_seco = (media_atual - med_seco) if (cond == "Com Chuva" and np.isfinite(media_atual) and np.isfinite(med_seco)) else 0.0

            if sub_i.empty:
                obs_txt = "Sem horas com chuva registradas nos 8 dias disponíveis (23–30/09) do CSV INMET 2026."
            elif cond == "Com Chuva":
                obs_txt = (
                    f"Chuva reduz a média térmica em {abs(delta_seco):.1f} °C ({len(sub_i)}h chuvosas; mín {t_s.min():.1f} °C, "
                    f"umidade média {sub_i['umidade_rel_pct'].mean():.0f}%), exigindo cuidado no piso Baixo térmico e proteção solar/chuva em 12 Vcc."
                )
            else:
                obs_txt = f"Regime predominante seco ({len(sub_i)}h): concentra os picos diurnos de radiação e temperatura máxima ({t_s.max():.1f} °C)."

            linhas_chuva.append(
                {
                    "Estacao_Ano": est_ano,
                    "Condicao": cond,
                    "Horas_INMET": int(len(sub_i)),
                    "Temp_Ar_Media_C": _r2(media_atual) if not sub_i.empty else None,
                    "Temp_Ar_Min_C": _r2(t_s.min()) if len(t_s) else None,
                    "Temp_Ar_P05_C": _r2(np.percentile(t_s, 5)) if len(t_s) else None,
                    "Temp_Ar_Max_C": _r2(t_s.max()) if len(t_s) else None,
                    "Delta_Temp_vs_Seco_C": _r2(delta_seco) if not sub_i.empty else None,
                    "Umidade_Media_Pct": _r2(sub_i["umidade_rel_pct"].mean(), 1) if not sub_i.empty else None,
                    "Radiacao_Media_Kj": _r2(sub_i["radiacao_kj_m2"].mean(), 1) if not sub_i.empty else None,
                    "Vento_Medio_ms": _r2(sub_i["vento_vel_ms"].mean()) if not sub_i.empty else None,
                    "Eventos_Temp_Scada": ev_temp,
                    "Eventos_Tensao_Scada": ev_tens,
                    "Observacao_Chuva": obs_txt,
                }
            )
    df_clima_chuva_seco = pd.DataFrame(linhas_chuva)

    # 3. Média Operacional Sistema_SCADA + OS 2026 por Estação do Ano x Grandeza
    os_por_est_ano: dict[str, int] = {}
    if not df_todas_os.empty:
        df_os_tmp = df_todas_os.copy()
        df_os_tmp["Estacao_Ano"] = _serie_estacao_ano(df_os_tmp["dt_os"])
        os_por_est_ano = {
            str(k): int(v)
            for k, v in df_os_tmp.groupby("Estacao_Ano")["wo_no"].nunique().items()
        }

    linhas_op: list[dict[str, Any]] = []
    for est_ano in ESTACOES_ANO_ORDEM:
        sub_ea = df_prod[df_prod["Estacao_Ano"] == est_ano]
        for gr, sub_g in sub_ea.groupby("grandeza", sort=True):
            vals = sub_g["valor_num"].dropna()
            if gr == "Temperatura":
                vals = vals[vals.between(3.0, 85.0)]
            linhas_op.append(
                {
                    "Estacao_Ano": est_ano,
                    "Grandeza": str(gr),
                    "Eventos_2026": int(len(sub_g)),
                    "Ativos_2026": int(sub_g["eh_alarme_ativo"].sum()),
                    "Chattering_15m_Pct": round(float(sub_g["eh_chattering_15m"].mean()), 4),
                    "Nao_Rec_Pct": round(float((sub_g["Reconhecimento"] == "Não reconhecido").mean()), 4),
                    "Media_Obs": _r2(vals.mean()) if len(vals) else None,
                    "P05_Obs": _r2(np.percentile(vals, 5)) if len(vals) else None,
                    "Mediana_Obs": _r2(vals.median()) if len(vals) else None,
                    "P95_Obs": _r2(np.percentile(vals, 95)) if len(vals) else None,
                    "OS_Abertas_Na_Estacao_Ano": os_por_est_ano.get(est_ano, 0),
                }
            )
    df_operacao_estacao_ano = pd.DataFrame(linhas_op)

    # 4. Matriz das 37 Estações Sistema_SCADA nas 4 Estações do Ano
    linhas_37: list[dict[str, Any]] = []
    for est in sorted(df_all["Estacao"].unique()):
        sub_e = df_all[df_all["Estacao"] == est].copy()
        sub_e["Estacao_Ano"] = _serie_estacao_ano(sub_e["dt"])
        regiao = "Regiao_A (estacao_meteorologica)" if int(sub_e["estacao_em_cgr"].iloc[0]) == 1 else "Interior / AREA_OP"

        ativos_ea = {
            ea: int(sub_e.loc[sub_e["Estacao_Ano"] == ea, "eh_alarme_ativo"].sum())
            for ea in ESTACOES_ANO_ORDEM
        }
        tot_at = sum(ativos_ea.values())

        def _tmed(ea: str) -> float | None:
            s = sub_e.loc[
                (sub_e["Estacao_Ano"] == ea) & (sub_e["grandeza"] == "Temperatura") & sub_e["valor_num"].between(3.0, 85.0),
                "valor_num",
            ].dropna()
            return round(float(s.mean()), 1) if not s.empty else None

        est_crit = max(ESTACOES_ANO_ORDEM, key=lambda ea: ativos_ea[ea]) if tot_at > 0 else "Sem ativos em 2026"
        sens = (
            "Ambiente Bancada (Onda P0)"
            if est == "TESTE LABORATÓRIO Regiao_A"
            else ("Forte variação térmica/solar" if sub_e["grandeza"].eq("Temperatura").any() or sub_e["grandeza"].eq("Tensão/Energia").any() else "Predomínio Pressão/Digital")
        )

        linhas_37.append(
            {
                "Estacao": est,
                "Regiao": regiao,
                "Ativos_Verao": ativos_ea[ESTACOES_ANO_ORDEM[0]],
                "Ativos_Outono": ativos_ea[ESTACOES_ANO_ORDEM[1]],
                "Ativos_Inverno": ativos_ea[ESTACOES_ANO_ORDEM[2]],
                "Ativos_Primavera": ativos_ea[ESTACOES_ANO_ORDEM[3]],
                "Total_Ativos_2026": tot_at,
                "Temp_Med_Verao_C": _tmed(ESTACOES_ANO_ORDEM[0]),
                "Temp_Med_Outono_C": _tmed(ESTACOES_ANO_ORDEM[1]),
                "Temp_Med_Inverno_C": _tmed(ESTACOES_ANO_ORDEM[2]),
                "Temp_Med_Primavera_C": _tmed(ESTACOES_ANO_ORDEM[3]),
                "Estacao_Ano_Critica": est_crit,
                "Sensibilidade_Climatica": sens,
            }
        )
    df_estacoes_scada_x_ano = (
        pd.DataFrame(linhas_37)
        .sort_values(["Total_Ativos_2026", "Estacao"], ascending=[False, True])
        .reset_index(drop=True)
    )

    return {
        "df_clima_geral": df_clima_geral,
        "df_clima_chuva_seco": df_clima_chuva_seco,
        "df_operacao_estacao_ano": df_operacao_estacao_ano,
        "df_estacoes_scada_x_ano": df_estacoes_scada_x_ano,
    }


def _garantir_faixa_mais_estreita(
    smb: float,
    sb: float,
    sa: float,
    sma: float,
    larga_b: float,
    larga_a: float,
    nao_negativo: bool = True,
) -> tuple[float, float, float, float]:
    """Garante invariantes físicos e estritamente (sa - sb) <= 0.90 * (larga_a - larga_b)."""
    smb, sb, sa, sma = _validar_invariantes_fisicos(smb, sb, sa, sma, nao_negativo=nao_negativo)
    w_larga = max(0.25, float(larga_a - larga_b))
    w_max = max(0.15, round(w_larga * 0.88, 2))
    if (sa - sb) >= w_larga - 0.04 or (sa - sb) > w_max:
        centro = (sb + sa) / 2.0
        # Mantém centro dentro da banda larga
        centro = max(larga_b + w_max * 0.52, min(larga_a - w_max * 0.52, centro))
        sb = round(max(0.05 if nao_negativo else -999.0, centro - w_max / 2.0), 2)
        sa = round(sb + w_max, 2)
        margem_ext = max(0.20, round(w_max * 0.18, 2))
        smb = round(max(0.0 if nao_negativo else -999.0, sb - margem_ext), 2)
        sma = round(sa + margem_ext, 2)
        smb, sb, sa, sma = _validar_invariantes_fisicos(smb, sb, sa, sma, nao_negativo=nao_negativo)
    return smb, sb, sa, sma


def _fmt_faixa_ba(b: float, a: float, mb: float, ma: float, unid: str) -> str:
    return f"{b:.2f}–{a:.2f} {unid} (crít {mb:.2f}/{ma:.2f})"


def gerar_comparativo_sazonal_largura(
    df_all: pd.DataFrame,
    df_plano: pd.DataFrame,
    df_temp_todas: pd.DataFrame,
    df_curta: pd.DataFrame,
    df_clima_geral: pd.DataFrame,
    res_reg_termica: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compara Estratégia A (Largura Maior Anual Fixa) vs. Estratégia B (Largura Menor Sazonal 4x/ano) nos 132 parâmetros."""
    df_work = df_all.copy()
    df_work["estacao_ano"] = _serie_estacao_ano(df_work["dt"])

    plano_lookup = {
        (str(r.Estacao), str(r.Tag)): r
        for r in df_plano.itertuples(index=False)
    }
    temp_lookup = {str(r.Estacao): r for r in df_temp_todas.itertuples(index=False)}
    ev_por_pair_est_tag = {
        (str(est), str(tag)): grp.sort_values("dt").reset_index(drop=True)
        for (est, tag), grp in df_work.groupby(["Estacao", "Tag"], sort=False)
    }

    prev_verao_por_est = res_reg_termica.get("previsao_verao_por_estacao", {})
    prev_padrao = float(res_reg_termica.get("previsao_verao_geral", 42.5))

    linhas: list[dict[str, Any]] = []
    larguras_a_temp: list[float] = []
    larguras_b_temp: list[float] = []
    larguras_a_press: list[float] = []
    larguras_b_press: list[float] = []
    ganhos_analogicos: list[float] = []

    for rc in df_curta.itertuples(index=False):
        est = str(rc.Estacao)
        tag = str(rc.Parametro_Tag)
        gr = str(rc.Grandeza)
        unid = str(rc.Unid)
        eh_lab = est == "TESTE LABORATÓRIO Regiao_A"
        eh_exp = any(
            k in est.upper()
            for k in ("ERS", "ERP", "FE01", "FE02", "FE03", "FE04", "SUZANO", "SITREL", "USINA", "LOGAS", "LOGÁS")
        )

        # Caso especial: Laboratório P0
        if eh_lab:
            linhas.append(
                {
                    "Estacao": est,
                    "Parametro_Tag": tag,
                    "Grandeza": gr,
                    "Unid": unid,
                    "Alarmes_Antes": int(rc.Alarmes_Antes),
                    "Larga_Muito_Baixo": None,
                    "Larga_Baixo": None,
                    "Larga_Alto": None,
                    "Larga_Muito_Alto": None,
                    "Largura_Banda_Larga": None,
                    "Histerese_Delay_Larga": "ISOLAR BANCADA (P0)",
                    "Alarmes_Larga_Fixa": 0,
                    "Verao_Faixa_B_A": "Suprimido em Prod.",
                    "Outono_Faixa_B_A": "Suprimido em Prod.",
                    "Inverno_Faixa_B_A": "Suprimido em Prod.",
                    "Primavera_Faixa_B_A": "Suprimido em Prod.",
                    "Largura_Media_Estreita": None,
                    "Ganho_Sensibilidade_Pct": 0.0,
                    "Histerese_Delay_Estreita": "ISOLAR BANCADA (P0)",
                    "Alarmes_Estreita_Sazonal": 0,
                    "Estrategia_Recomendada": "ISOLAR BANCADA (P0)",
                    "Calendario_Troca_Scada": "Isolar permanentemente da tela de produção",
                    "Analise_No_Ano_e_Porque": (
                        "Estação de teste/bancada com valores artificiais. Deve ser isolada da operação em qualquer estação do ano "
                        "(não faz sentido calibrar banda larga nem sazonal para produção)."
                    ),
                }
            )
            continue

        # Localiza sub-dataframe histórico (ou vazio para as 15 temperaturas preventivas)
        p_row = plano_lookup.get((est, tag))
        t_row = temp_lookup.get(est)
        sub = ev_por_pair_est_tag.get((est, tag), pd.DataFrame())
        ativos_antes = int(rc.Alarmes_Antes)
        n_tot = int(getattr(p_row, "Total_Eventos_2026", 0)) if p_row is not None else 0

        # Caso Digital / Segurança
        if gr == "Digital/Segurança":
            eh_shutoff = "Shut-off" in tag
            delay_larga = int(getattr(p_row, "On_Delay_Segundos", 10)) if eh_shutoff else 150
            sim_a = (
                _simular_par_contrafactual(
                    sub=sub, grandeza=gr, tag=tag,
                    novo_mb=None, novo_b=None, novo_a=None, novo_ma=None,
                    deadband=0.0, on_delay_seg=delay_larga, eh_lab=False,
                )
                if not sub.empty
                else {"alarmes_ativos_depois": 0}
            )
            delays_est = (
                {ea: delay_larga for ea in ESTACOES_ANO_ORDEM}
                if eh_shutoff
                else {
                    ESTACOES_ANO_ORDEM[0]: 180,
                    ESTACOES_ANO_ORDEM[1]: 90,
                    ESTACOES_ANO_ORDEM[2]: 60,
                    ESTACOES_ANO_ORDEM[3]: 150,
                }
            )
            dep_b = 0
            if not sub.empty:
                for ea in ESTACOES_ANO_ORDEM:
                    sub_ea = sub[sub["estacao_ano"] == ea]
                    if sub_ea.empty:
                        continue
                    sim_ea = _simular_par_contrafactual(
                        sub=sub_ea, grandeza=gr, tag=tag,
                        novo_mb=None, novo_b=None, novo_a=None, novo_ma=None,
                        deadband=0.0, on_delay_seg=delays_est[ea], eh_lab=False,
                    )
                    dep_b += int(sim_ea["alarmes_ativos_depois"])

            if eh_shutoff:
                estr = "Fixa Anual (Segurança)"
                cal = "Manter fixa o ano todo (segurança)"
                txt_b = lambda ea: f"Delay {delays_est[ea]}s (Fixo)"
                why = (
                    f"Chave discreta de segurança ({ativos_antes} disparos): NÃO se afrouxa por clima/estação do ano. "
                    f"Manter Prioridade Alta e On-Delay fixo ({delay_larga}s) contra repique mecânico durante o ano todo."
                )
            else:
                estr = "B - Estreita Sazonal" if ativos_antes >= 15 and dep_b <= int(sim_a["alarmes_ativos_depois"]) else "A - Larga Fixa"
                cal = "20/Mar | 21/Jun | 23/Set | 21/Dez (4x/ano)" if estr.startswith("B") else "Configurar 1x fixa (150s)"
                txt_b = lambda ea: f"Delay {delays_est[ea]}s"
                why = (
                    f"Variável digital ({ativos_antes} eventos): Estratégia A usa On-Delay anual fixo de {delay_larga}s; "
                    f"Estratégia B ajusta por clima (180s/150s em Verão/Primavera chuvosos com tempestades e 60–90s no Outono/Inverno seco). "
                    f"Resultado: {sim_a['alarmes_ativos_depois']} (A) vs {dep_b} (B)."
                )

            linhas.append(
                {
                    "Estacao": est,
                    "Parametro_Tag": tag,
                    "Grandeza": gr,
                    "Unid": unid,
                    "Alarmes_Antes": ativos_antes,
                    "Larga_Muito_Baixo": None,
                    "Larga_Baixo": None,
                    "Larga_Alto": None,
                    "Larga_Muito_Alto": None,
                    "Largura_Banda_Larga": None,
                    "Histerese_Delay_Larga": f"Digital | RTU Delay {delay_larga}s | Fixo",
                    "Alarmes_Larga_Fixa": int(sim_a["alarmes_ativos_depois"]),
                    "Verao_Faixa_B_A": txt_b(ESTACOES_ANO_ORDEM[0]),
                    "Outono_Faixa_B_A": txt_b(ESTACOES_ANO_ORDEM[1]),
                    "Inverno_Faixa_B_A": txt_b(ESTACOES_ANO_ORDEM[2]),
                    "Primavera_Faixa_B_A": txt_b(ESTACOES_ANO_ORDEM[3]),
                    "Largura_Media_Estreita": None,
                    "Ganho_Sensibilidade_Pct": 0.0,
                    "Histerese_Delay_Estreita": f"RTU Sazonal {min(delays_est.values())}–{max(delays_est.values())}s",
                    "Alarmes_Estreita_Sazonal": int(dep_b),
                    "Estrategia_Recomendada": estr,
                    "Calendario_Troca_Scada": cal,
                    "Analise_No_Ano_e_Porque": why,
                }
            )
            continue

        # Demais grandezas analógicas: Temperatura, Pressão, Vazão, Tensão/Energia
        if p_row is not None:
            novo_mb = float(p_row.Novo_Muito_Baixo)
            novo_b = float(p_row.Novo_Baixo)
            novo_a = float(p_row.Novo_Alto)
            novo_ma = float(p_row.Novo_Muito_Alto)
            db_base = float(p_row.Deadband_Histerese)
            delay_base = int(p_row.On_Delay_Segundos)
            med_ref = float(p_row.Mediana_Obs) if _eh_finito(p_row.Mediana_Obs) else ((novo_b + novo_a) / 2.0)
            corr_tar = float(p_row.Corr_Temp_Ar) if _eh_finito(p_row.Corr_Temp_Ar) else 0.0
        else:
            # 15 temperaturas preventivas sem ocorrência no histórico
            novo_mb = float(getattr(t_row, "Nova_Temp_Muito_Baixa_C", 3.0 if eh_exp else 4.0))
            novo_b = float(getattr(t_row, "Nova_Temp_Baixa_C", 6.0 if eh_exp else 7.0))
            novo_a = float(getattr(t_row, "Nova_Temp_Alta_C", 45.5))
            novo_ma = float(getattr(t_row, "Nova_Temp_Muito_Alta_C", 50.5))
            db_base = 2.0
            delay_base = 300
            med_ref = 24.0
            corr_tar = 0.0

        # --- Estratégia A (Largura Maior — Anual Fixa) ---
        if gr == "Temperatura":
            l_mb = 3.0 if eh_exp else 4.0
            l_b = 6.0 if eh_exp else 7.0
            l_a = max(46.5, round(novo_a + 1.0, 1))
            l_ma = round(l_a + 5.0, 1)
            db_larga = 2.5
            delay_larga = 300
            l_mb, l_b, l_a, l_ma = _validar_invariantes_fisicos(l_mb, l_b, l_a, l_ma, nao_negativo=True)
        elif gr == "Tensão/Energia":
            if novo_a >= 80.0:  # Vac
                l_mb = round(novo_mb * 0.96, 1)
                l_b = round(novo_b * 0.97, 1)
                l_a = round(novo_a * 1.03, 1)
                l_ma = round(novo_ma * 1.04, 1)
                delay_larga = 180
            elif novo_b >= 20.0:  # 24 Vdc
                l_mb, l_b = 20.8, 22.2
                l_a = round(novo_a + 1.0, 1)
                l_ma = round(novo_ma + 1.2, 1)
                delay_larga = 360
            elif novo_a <= 5.0:  # 3.6 V Lítio
                l_mb, l_b, l_a, l_ma = 2.9, 3.1, 4.1, 4.4
                delay_larga = 360
            else:  # 12 Vcc solar (incl. boost)
                l_mb, l_b = 10.4, 11.3
                l_a = round(novo_a + 0.6, 1)
                l_ma = round(novo_ma + 0.6, 1)
                delay_larga = 360
            db_larga = round(max(0.12, db_base * 1.25), 2)
            l_mb, l_b, l_a, l_ma = _validar_invariantes_fisicos(l_mb, l_b, l_a, l_ma, nao_negativo=True)
        else:  # Pressão / Vazão
            delta_l = max(0.30, round(0.04 * max(med_ref, 1.0), 2))
            l_b = round(max(0.05, novo_b - delta_l), 2)
            l_mb = round(max(0.0, novo_mb - round(delta_l * 1.3, 2)), 2)
            l_a = round(novo_a + delta_l, 2)
            l_ma = round(novo_ma + round(delta_l * 1.3, 2), 2)
            db_larga = round(max(0.20, db_base * 1.25), 2)
            delay_larga = 90
            l_mb, l_b, l_a, l_ma = _validar_invariantes_fisicos(l_mb, l_b, l_a, l_ma, nao_negativo=True)

        w_larga = round(l_a - l_b, 2)
        if not sub.empty:
            sim_larga = _simular_par_contrafactual(
                sub=sub, grandeza=gr, tag=tag,
                novo_mb=l_mb, novo_b=l_b, novo_a=l_a, novo_ma=l_ma,
                deadband=db_larga, on_delay_seg=delay_larga, eh_lab=False,
            )
            dep_a = int(sim_larga["alarmes_ativos_depois"])
        else:
            dep_a = 0

        # --- Estratégia B (Largura Menor — Sazonal 4x/ano) ---
        faixas_sazonais: dict[str, tuple[float, float, float, float]] = {}
        if gr == "Temperatura":
            db_est = 1.5
            delay_est = 180
            ref_v = float(prev_verao_por_est.get(est, prev_padrao))
            teto_quente = max(46.0, min(51.0, round(max(novo_a - 0.5, ref_v + 2.0), 1)))
            escala_t = {
                ESTACOES_ANO_ORDEM[0]: (8.0 if eh_exp else 10.0, 11.0 if eh_exp else 13.0, teto_quente, round(teto_quente + 4.0, 1)),
                ESTACOES_ANO_ORDEM[1]: (3.0 if eh_exp else 4.5, 6.0 if eh_exp else 7.5, 43.0, 47.0),
                ESTACOES_ANO_ORDEM[2]: (2.5 if eh_exp else 4.0, 5.5 if eh_exp else 7.0, 41.0, 45.0),
                ESTACOES_ANO_ORDEM[3]: (6.5 if eh_exp else 8.0, 9.5 if eh_exp else 11.0, round(max(46.5, teto_quente + 0.5), 1), round(max(46.5, teto_quente + 0.5) + 4.0, 1)),
            }
            for ea, (smb, sb, sa, sma) in escala_t.items():
                faixas_sazonais[ea] = _garantir_faixa_mais_estreita(smb, sb, sa, sma, l_b, l_a, nao_negativo=True)
        elif gr == "Tensão/Energia":
            db_est = round(max(0.08, db_base * 0.80), 2)
            delay_est = 90 if novo_a >= 80.0 else 240
            if novo_a >= 80.0:  # Vac
                aj_s = {ESTACOES_ANO_ORDEM[0]: 0.0, ESTACOES_ANO_ORDEM[1]: -0.5, ESTACOES_ANO_ORDEM[2]: -1.0, ESTACOES_ANO_ORDEM[3]: 0.0}
                for ea, d in aj_s.items():
                    smb, sb = round(novo_mb + 2.0, 1), round(novo_b + 2.5, 1)
                    sa, sma = round(novo_a - 2.0 + d, 1), round(novo_ma - 2.0 + d, 1)
                    faixas_sazonais[ea] = _garantir_faixa_mais_estreita(smb, sb, sa, sma, l_b, l_a, nao_negativo=True)
            elif novo_b >= 20.0:  # 24 Vdc
                aj_s = {ESTACOES_ANO_ORDEM[0]: 0.0, ESTACOES_ANO_ORDEM[1]: -0.4, ESTACOES_ANO_ORDEM[2]: -0.7, ESTACOES_ANO_ORDEM[3]: 0.0}
                for ea, d in aj_s.items():
                    faixas_sazonais[ea] = _garantir_faixa_mais_estreita(
                        21.8, 23.2, round(novo_a + d, 1), round(novo_ma + d - 0.3, 1), l_b, l_a, nao_negativo=True
                    )
            elif novo_a <= 5.0:  # 3.6 V
                for ea in ESTACOES_ANO_ORDEM:
                    faixas_sazonais[ea] = _garantir_faixa_mais_estreita(3.15, 3.35, 3.85, 4.10, l_b, l_a, nao_negativo=True)
            else:  # 12 Vcc (inclusive sistemas solar/boost)
                teto_s = {
                    ESTACOES_ANO_ORDEM[0]: (11.1, 11.9, round(novo_a, 1), round(novo_a + 0.8, 1)),
                    ESTACOES_ANO_ORDEM[1]: (10.9, 11.7, round(novo_a - 0.4, 1), round(novo_a + 0.4, 1)),
                    ESTACOES_ANO_ORDEM[2]: (10.8, 11.6, round(novo_a - 0.7, 1), round(novo_a + 0.1, 1)),
                    ESTACOES_ANO_ORDEM[3]: (11.1, 11.9, round(novo_a, 1), round(novo_a + 0.8, 1)),
                }
                for ea, (smb, sb, sa, sma) in teto_s.items():
                    faixas_sazonais[ea] = _garantir_faixa_mais_estreita(smb, sb, sa, sma, l_b, l_a, nao_negativo=True)
        else:  # Pressão / Vazão
            db_est = round(max(0.10, db_base * 0.85), 2)
            delay_est = 45
            # Modulação leve de demanda sazonal caso a estação tenha poucos pontos em um trimestre
            fator_dem = {
                ESTACOES_ANO_ORDEM[0]: 0.0,
                ESTACOES_ANO_ORDEM[1]: -0.02,
                ESTACOES_ANO_ORDEM[2]: -0.04,
                ESTACOES_ANO_ORDEM[3]: 0.02,
            }
            for ea in ESTACOES_ANO_ORDEM:
                sub_ea = sub[sub["estacao_ano"] == ea] if not sub.empty else pd.DataFrame()
                vals_ea = sub_ea["valor_num"].dropna().to_numpy() if not sub_ea.empty else np.array([])
                if len(vals_ea) >= 15:
                    low_s, med_s, high_s, _ = _estimar_nucleo_operacional_gmm(vals_ea, eh_pressao=(gr == "Pressão"))
                    m_e = max(0.18, round(0.035 * max(med_s, 1.0), 2))
                    ext_e = max(0.28, round(0.065 * max(med_s, 1.0), 2))
                    sb = round(max(0.08, low_s - m_e), 2)
                    smb = round(max(0.0, sb - ext_e), 2)
                    sa = round(high_s + m_e, 2)
                    sma = round(sa + ext_e, 2)
                else:
                    # Estreita 18% para dentro em torno da faixa padrão com leve deslocamento sazonal
                    meio = (novo_b + novo_a) / 2.0 + round(fator_dem[ea] * max(med_ref, 1.0), 2)
                    half_w = max(0.22, round((novo_a - novo_b) * 0.41, 2))
                    sb = round(max(0.08, meio - half_w), 2)
                    sa = round(sb + 2.0 * half_w, 2)
                    ext_e = max(0.25, round(half_w * 0.35, 2))
                    smb = round(max(0.0, sb - ext_e), 2)
                    sma = round(sa + ext_e, 2)
                faixas_sazonais[ea] = _garantir_faixa_mais_estreita(smb, sb, sa, sma, l_b, l_a, nao_negativo=True)

        # Simulação contrafactual sazonal (cada evento avaliado contra os limites da sua estação do ano)
        dep_b = 0
        if not sub.empty:
            for ea in ESTACOES_ANO_ORDEM:
                sub_ea = sub[sub["estacao_ano"] == ea]
                if sub_ea.empty:
                    continue
                smb, sb, sa, sma = faixas_sazonais[ea]
                sim_ea = _simular_par_contrafactual(
                    sub=sub_ea, grandeza=gr, tag=tag,
                    novo_mb=smb, novo_b=sb, novo_a=sa, novo_ma=sma,
                    deadband=db_est, on_delay_seg=delay_est, eh_lab=False,
                )
                dep_b += int(sim_ea["alarmes_ativos_depois"])

        larguras_b = [sa - sb for (_, sb, sa, _) in faixas_sazonais.values()]
        w_estreita = round(float(np.mean(larguras_b)), 2)
        ganho_sens = round(max(0.01, (w_larga - w_estreita) / w_larga), 4)

        if gr == "Temperatura":
            larguras_a_temp.append(w_larga)
            larguras_b_temp.append(w_estreita)
        elif gr == "Pressão":
            larguras_a_press.append(w_larga)
            larguras_b_press.append(w_estreita)
        ganhos_analogicos.append(ganho_sens)

        # Critério objetivo de recomendação entre A (Anual Fixa) e B (Sazonal 4x/ano)
        if n_tot < 15:
            estr = "A - Larga Fixa"
            cal = "Configurar 1x fixa (+ validar P&ID)"
            razao_dec = "Baixa amostragem (< 15 eventos): faixa larga fixa evita ruído por variação sazonal sem exigir troca trimestral."
        elif dep_b + 3 < dep_a or (gr == "Temperatura" and ativos_antes >= 30 and ganho_sens >= 0.12) or (abs(corr_tar) >= 0.35 and ativos_antes >= 25):
            estr = "B - Estreita Sazonal"
            cal = "20/Mar | 21/Jun | 23/Set | 21/Dez (4x/ano)"
            razao_dec = (
                f"Forte influência climática ou redução adicional simulada ({dep_b} em B vs {dep_a} em A) e +{ganho_sens:.0%} de detecção precoce "
                "justificam o ajuste trimestral."
            )
        else:
            estr = "A - Larga Fixa"
            cal = "Configurar 1x fixa (0 trocas/ano)"
            razao_dec = (
                f"Estratégia A já mantém {dep_a} alarmes ({'igual' if dep_a == dep_b else f'vs {dep_b} na B'}) sem exigir manutenção manual 4×/ano no Sistema_SCADA; "
                f"Estratégia B fica disponível se desejar +{ganho_sens:.0%} de sensibilidade precoce."
            )

        analise_completa = (
            f"[ESTRATÉGIA A - Sistema_SCADA FIXO] [{l_mb:.2f}/{l_b:.2f} – {l_a:.2f}/{l_ma:.2f} {unid}] (largura {w_larga:.2f} {unid}, "
            f"RTU/Campo deadband ±{db_larga:.2f}, delay {delay_larga}s) -> {dep_a} alarmes ativos. "
            f"[ESTRATÉGIA B - Sistema_SCADA SAZONAL 4x/ANO] Verão {faixas_sazonais[ESTACOES_ANO_ORDEM[0]][1]:.2f}–{faixas_sazonais[ESTACOES_ANO_ORDEM[0]][2]:.2f} | "
            f"Outono {faixas_sazonais[ESTACOES_ANO_ORDEM[1]][1]:.2f}–{faixas_sazonais[ESTACOES_ANO_ORDEM[1]][2]:.2f} | "
            f"Inverno {faixas_sazonais[ESTACOES_ANO_ORDEM[2]][1]:.2f}–{faixas_sazonais[ESTACOES_ANO_ORDEM[2]][2]:.2f} | "
            f"Primavera {faixas_sazonais[ESTACOES_ANO_ORDEM[3]][1]:.2f}–{faixas_sazonais[ESTACOES_ANO_ORDEM[3]][2]:.2f} {unid} "
            f"(largura média {w_estreita:.2f} {unid}, +{ganho_sens:.1%} mais estreita/sensível; RTU ±{db_est:.2f}, {delay_est}s) -> {dep_b} alarmes ativos. "
            f"[DECISÃO] {estr}: {razao_dec}"
        )

        linhas.append(
            {
                "Estacao": est,
                "Parametro_Tag": tag,
                "Grandeza": gr,
                "Unid": unid,
                "Alarmes_Antes": ativos_antes,
                "Larga_Muito_Baixo": l_mb,
                "Larga_Baixo": l_b,
                "Larga_Alto": l_a,
                "Larga_Muito_Alto": l_ma,
                "Largura_Banda_Larga": w_larga,
                "Histerese_Delay_Larga": f"RTU ±{db_larga:.2f} {unid} | {delay_larga}s | 0 trocas/ano",
                "Alarmes_Larga_Fixa": dep_a,
                "Verao_Faixa_B_A": _fmt_faixa_ba(*faixas_sazonais[ESTACOES_ANO_ORDEM[0]][1:3], faixas_sazonais[ESTACOES_ANO_ORDEM[0]][0], faixas_sazonais[ESTACOES_ANO_ORDEM[0]][3], unid),
                "Outono_Faixa_B_A": _fmt_faixa_ba(*faixas_sazonais[ESTACOES_ANO_ORDEM[1]][1:3], faixas_sazonais[ESTACOES_ANO_ORDEM[1]][0], faixas_sazonais[ESTACOES_ANO_ORDEM[1]][3], unid),
                "Inverno_Faixa_B_A": _fmt_faixa_ba(*faixas_sazonais[ESTACOES_ANO_ORDEM[2]][1:3], faixas_sazonais[ESTACOES_ANO_ORDEM[2]][0], faixas_sazonais[ESTACOES_ANO_ORDEM[2]][3], unid),
                "Primavera_Faixa_B_A": _fmt_faixa_ba(*faixas_sazonais[ESTACOES_ANO_ORDEM[3]][1:3], faixas_sazonais[ESTACOES_ANO_ORDEM[3]][0], faixas_sazonais[ESTACOES_ANO_ORDEM[3]][3], unid),
                "Largura_Media_Estreita": w_estreita,
                "Ganho_Sensibilidade_Pct": ganho_sens,
                "Histerese_Delay_Estreita": f"RTU ±{db_est:.2f} {unid} | {delay_est}s | 4 trocas/ano",
                "Alarmes_Estreita_Sazonal": dep_b,
                "Estrategia_Recomendada": estr,
                "Calendario_Troca_Scada": cal,
                "Analise_No_Ano_e_Porque": analise_completa,
            }
        )

    df_sazonal = pd.DataFrame(linhas)

    tot_antes = int(df_sazonal["Alarmes_Antes"].sum())
    tot_a = int(df_sazonal["Alarmes_Larga_Fixa"].sum())
    tot_b = int(df_sazonal["Alarmes_Estreita_Sazonal"].sum())
    red_a = (tot_antes - tot_a) / tot_antes if tot_antes > 0 else 0.0
    red_b = (tot_antes - tot_b) / tot_antes if tot_antes > 0 else 0.0
    qtd_rec_a = int(df_sazonal["Estrategia_Recomendada"].str.startswith("A -").sum())
    qtd_rec_b = int(df_sazonal["Estrategia_Recomendada"].str.startswith("B -").sum())

    df_resumo_estrat = pd.DataFrame(
        [
            {
                "Estrategia": "Estratégia A — Largura Maior (Anual Fixa)",
                "Trocas_No_Ano": "0 trocas/ano (configura 1 vez)",
                "Pares_Recomendados": qtd_rec_a,
                "Alarmes_Antes": tot_antes,
                "Alarmes_Depois": tot_a,
                "Reducao_Pct": round(red_a, 4),
                "Largura_Media_Temp_C": round(float(np.mean(larguras_a_temp)), 2) if larguras_a_temp else 0.0,
                "Largura_Media_Pressao": round(float(np.mean(larguras_a_press)), 2) if larguras_a_press else 0.0,
                "Ganho_Sensibilidade_Medio_Pct": 0.0,
                "Vantagens_e_Riscos": (
                    "Zero trabalho de reprogramação trimestral no Sistema_SCADA; cobre frentes frias chuvosas (8,3 °C) até pico de verão (37,2 °C). "
                    "Risco: banda mais larga detecta desvios suaves de temperatura/pressão um pouco mais tarde."
                ),
            },
            {
                "Estrategia": "Estratégia B — Largura Menor (Sazonal 4×/ano)",
                "Trocas_No_Ano": "4 trocas/ano (20/Mar, 21/Jun, 23/Set, 21/Dez)",
                "Pares_Recomendados": qtd_rec_b,
                "Alarmes_Antes": tot_antes,
                "Alarmes_Depois": tot_b,
                "Reducao_Pct": round(red_b, 4),
                "Largura_Media_Temp_C": round(float(np.mean(larguras_b_temp)), 2) if larguras_b_temp else 0.0,
                "Largura_Media_Pressao": round(float(np.mean(larguras_b_press)), 2) if larguras_b_press else 0.0,
                "Ganho_Sensibilidade_Medio_Pct": round(float(np.mean(ganhos_analogicos)), 4) if ganhos_analogicos else 0.0,
                "Vantagens_e_Riscos": (
                    "Faixa mais justa e sensível em cada parte do ano (alerta antes em desvios térmicos e de bateria no inverno/verão). "
                    "Risco operacional: exige disciplina para atualizar os limiares no Sistema_SCADA na virada das 4 estações."
                ),
            },
        ]
    )

    return df_sazonal, df_resumo_estrat
