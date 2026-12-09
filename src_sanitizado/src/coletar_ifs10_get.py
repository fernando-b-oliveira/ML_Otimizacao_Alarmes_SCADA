"""Extrator local 100% HTTP GET das APIs OData v4 do IFS10 (OS, Tarefas, 0800 e Medições RDS)."""

from __future__ import annotations

import argparse
import getpass
import html as html_lib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin

import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

RAIZ_EXEC = Path(__file__).resolve().parents[1]
if str(RAIZ_EXEC) not in sys.path:
    sys.path.insert(0, str(RAIZ_EXEC))

from src import config

BASE_URL = "https://erp.empresa.local"
PROJ_URL = f"{BASE_URL}/main/ifsapplications/projection/v1"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

SELECT_WORK_ORDER = (
    "WoNo,RegDate,RealSDate,RealFDate,PlanSDate,PlanFDate,"
    "MchCode,MchCodeContract,MchCodeDescription,Address1,City,"
    "Objstate,WoStatusId,WorkTypeId,PriorityId,"
    "ErrDescr,ErrDescrLo,ErrSymptom,ErrType,ErrDiscoverCode,"
    "ErrCause,ErrCauseLo,WorkDone,PerformedActionId,ReportedBy"
)
SELECT_WORK_TASK = (
    "TaskSeq,WoNo,Site,CreatedDate,ReportedDate,ActualStart,ActualFinish,"
    "Objstate,WoStatus,WorkTypeId,PriorityId,"
    "ActualObjectId,ActualObjectSite,ActualObjectDescription,ReportedObjectId,"
    "Description,LongDescription,ErrorSymptom,ErrorType,ErrorCause,ErrorCauseLong,"
    "ErrorDiscoverCode,Remark,ActionTaken,PerformedWork,FailingComponent,TestPointId"
)
SELECT_MEAS_RDS = (
    "ValuesSeq,Contract,MchCode,TestPointId,ParameterCode,"
    "MeasuredValue,MeasuredValueUom,RegDate,RegistrationDate,"
    "MeasurementNote,Remark,MeasurementType"
)
SELECT_EQUIPMENT = (
    "Contract,MchCode,MchName,MchType,ObjLevel,LocationId,"
    "SupMchCode,OperationalStatusDb,ChildObjects,TestPoints"
)

DICIONARIOS_GET: dict[str, tuple[str, str]] = {
    "work_types": ("WorkTypesHandling.svc/WorkTypeSet", "WorkTypeId,Description,WorkTypeCategory"),
    "symptoms": ("WorkOrderSymptomCodeHandling.svc/WorkOrderSymptCodeSet", "ErrSymptom,Description,BlockLovUse"),
    "fault_types": ("WorkOrderFaultTypeCodeHandling.svc/WorkOrderTypeCodeSet", "ErrType,Description,BlockLovUse"),
    "causes": ("MaintenanceCausesHandling.svc/MaintenanceCauseCodeSet", "ErrCause,Description,BlockLovUse"),
    "maintenance_actions": ("MaintenanceActionsHandling.svc/MaintenanceActionSet", "ActionCodeId,Description,Objstate"),
}


def _unescape(texto: str | None) -> str:
    return html_lib.unescape(texto or "")


def _extrair_attr(attrs: str, nome: str) -> str:
    m = re.search(
        r"(?:^|\s)" + nome + r'''\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))''',
        attrs,
        re.I,
    )
    if not m:
        return ""
    return m.group(1) or m.group(2) or m.group(3) or ""


def _parse_form_html(body: str) -> dict[str, Any] | None:
    fm = re.search(r"<form\b([^>]*)>(.*?)</form>", body or "", re.I | re.S)
    if not fm:
        return None
    inputs: dict[str, str] = {}
    for im in re.finditer(r"<input\b([^>]*)/?>", fm.group(2), re.I | re.S):
        attrs = im.group(1)
        if _extrair_attr(attrs, "type").lower() in ("submit", "button", "reset", "image"):
            continue
        nome = _unescape(_extrair_attr(attrs, "name"))
        if nome:
            inputs[nome] = _unescape(_extrair_attr(attrs, "value"))
    return {
        "action": _unescape(_extrair_attr(fm.group(1), "action")),
        "method": _extrair_attr(fm.group(1), "method"),
        "inputs": inputs,
    }


def _erro_login_html(body: str) -> str | None:
    m = re.search(r'<label[^>]*id\s*=\s*["\']error-label["\'][^>]*>(.*?)</label>', body or "", re.I | re.S)
    if not m:
        return None
    txt = re.sub(r"\s+", " ", _unescape(re.sub(r"<[^>]+>", " ", m.group(1)))).strip()
    return txt or None


def _sessao_web_ok(url: str, body: str) -> bool:
    u = str(url or "").lower()
    return (
        "/main/ifsapplications/web" in u
        and "/openid-connect-provider/" not in u
        and 'name="password"' not in (body or "")
    )


def construir_filtro_lote_odata(
    campo: str,
    valores: list[str],
    data_campo: str | None = None,
    data_inicio: str | None = None,
) -> str:
    """Monta cláusula $filter OData v4 segura para lotes de códigos com filtro opcional de data."""
    partes_or = []
    for val in valores:
        escaped = str(val).replace("'", "''")
        partes_or.append(f"{campo} eq '{escaped}'")
    clausula_or = "(" + " or ".join(partes_or) + ")" if len(partes_or) > 1 else partes_or[0]
    if data_campo and data_inicio:
        return f"{data_campo} ge {data_inicio}T00:00:00Z and {clausula_or}"
    return clausula_or


def validar_somente_get_em_projecoes(codigo_fonte: str | None = None) -> bool:
    """Garante por análise estática que nenhuma projeção .svc é chamada fora de HTTP GET."""
    src_txt = codigo_fonte if codigo_fonte is not None else Path(__file__).read_text(encoding="utf-8")
    padrao_mutante = re.compile(
        r"\.(?:post|put|patch|delete)\s*\([^)]*(?:\.svc|PROJ_URL|projection/v1)",
        re.IGNORECASE | re.DOTALL,
    )
    return padrao_mutante.search(src_txt) is None


class ClienteIfs10Get:
    """Cliente OData v4 estritamente GET para projeções do IFS Applications 10."""

    def __init__(self, usuario: str, senha: str) -> None:
        self.usuario = usuario
        self._senha = senha
        self.sessao: requests.Session | None = None

    def autenticar(self) -> None:
        s = requests.Session()
        s.verify = False
        s.headers.update({"User-Agent": USER_AGENT})
        h_html = {"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}

        resp = s.get(f"{BASE_URL}/main/ifsapplications/web/", headers=h_html, timeout=30)
        if not _sessao_web_ok(resp.url, resp.text):
            form = _parse_form_html(resp.text)
            if not form or ("username" not in form["inputs"] and 'name="username"' not in resp.text):
                raise RuntimeError(f"Tela de login OIDC não reconhecida (HTTP {resp.status_code}).")
            payload_oidc = dict(form["inputs"], username=self.usuario, password=self._senha)
            resp = s.post(urljoin(resp.url, form["action"]), data=payload_oidc, headers=h_html, timeout=30)
            for _ in range(6):
                err = _erro_login_html(resp.text)
                if err:
                    raise RuntimeError(f"IFS10 recusou o login: {err}")
                if _sessao_web_ok(resp.url, resp.text):
                    break
                f_next = _parse_form_html(resp.text)
                if not f_next or not f_next["action"] or "username" in f_next["inputs"] or "password" in f_next["inputs"]:
                    break
                alvo = urljoin(resp.url, f_next["action"])
                if (f_next["method"] or "POST").upper() == "GET":
                    resp = s.get(alvo, params=f_next["inputs"], headers=h_html, timeout=30)
                else:
                    resp = s.post(alvo, data=f_next["inputs"], headers=h_html, timeout=30)

        s.get(f"{BASE_URL}/main/ifsapplications/web/", headers=h_html, timeout=30)
        s.headers.update(
            {
                "Accept": "application/json",
                "X-Requested-With": "XMLHttpRequest",
                "Referer": f"{BASE_URL}/main/ifsapplications/web/",
            }
        )
        xsrf = next((c.value for c in s.cookies if "XSRF" in c.name.upper()), None)
        if xsrf:
            s.headers["X-XSRF-TOKEN"] = requests.utils.unquote(xsrf)

        chk = s.get(f"{PROJ_URL}/ClientContext.svc/CompanyContexts?$top=1", timeout=25)
        if chk.status_code != 200 or "json" not in chk.headers.get("content-type", ""):
            raise RuntimeError(f"Sessão OData IFS10 inválida (HTTP {chk.status_code}).")
        self.sessao = s

    def get_json(self, rota_relativa: str, timeout: int = 25) -> dict[str, Any]:
        """Executa exclusivamente HTTP GET nas projeções OData do IFS10."""
        assert self.sessao is not None, "Chame autenticar() antes de consultar."
        url = f"{PROJ_URL}/{rota_relativa.lstrip('/')}"
        for tentativa in range(2):
            resp = self.sessao.get(url, timeout=timeout, allow_redirects=False)
            ct = resp.headers.get("content-type", "")
            if resp.status_code in (301, 302, 401) or (resp.status_code == 200 and "text/html" in ct):
                if tentativa == 0:
                    self.autenticar()
                    continue
            if resp.status_code != 200:
                raise RuntimeError(f"GET {rota_relativa} falhou com HTTP {resp.status_code}: {resp.text[:240]}")
            return resp.json()
        raise RuntimeError(f"GET {rota_relativa} não retornou JSON válido.")

    def coletar_paginado_get(
        self,
        entity_path: str,
        select_cols: str,
        filtro: str | None = None,
        orderby: str | None = None,
        page_size: int = 500,
        pausa_seg: float = 0.2,
    ) -> list[dict[str, Any]]:
        """Pagina via GET ($top/$skip) até exaurir todos os registros do filtro."""
        registros: list[dict[str, Any]] = []
        skip = 0
        while True:
            params = [f"$select={select_cols}", f"$top={page_size}", f"$skip={skip}"]
            if filtro:
                params.append(f"$filter={quote(filtro, safe='()=<>:TZ ')}")
            if orderby:
                params.append(f"$orderby={quote(orderby, safe=' ')}")
            qs = "&".join(params)
            dados = self.get_json(f"{entity_path}?{qs}")
            lote = dados.get("value", [])
            if not isinstance(lote, list):
                break
            registros.extend(lote)
            if len(lote) < page_size:
                break
            skip += page_size
            time.sleep(pausa_seg)
        return registros


def _dividir_lotes(itens: list[str], tam: int = 6) -> list[list[str]]:
    return [itens[i : i + tam] for i in range(0, len(itens), tam)]


def coletar_snapshot_ifs10(
    cliente: ClienteIfs10Get,
    data_inicio: str = "2026-01-01",
    incluir_rds: bool = True,
    arq_saida: Path = config.ARQ_IFS10_DADOS,
) -> dict[str, Any]:
    """Coleta 100% via GET dicionários, equipamentos, OS, 0800, tarefas e medições RDS."""
    mch_codes = sorted(config.MAPA_MCH_CODE_ESTACAO.keys())
    lotes_mch = _dividir_lotes(mch_codes, tam=6)

    print("[IFS10-GET 1/5] Carregando dicionários de domínio e cadastro das 34 estações...")
    dictionaries: dict[str, list[dict[str, Any]]] = {}
    for nome_dic, (rota_dic, sel_dic) in DICIONARIOS_GET.items():
        dictionaries[nome_dic] = cliente.coletar_paginado_get(rota_dic, sel_dic, page_size=250)

    equipment: list[dict[str, Any]] = []
    for lote in lotes_mch:
        flt = construir_filtro_lote_odata("MchCode", lote)
        equipment.extend(
            cliente.coletar_paginado_get(
                "EquipmentObjectNavigatorHandling.svc/EquipmentFunctionalSet",
                SELECT_EQUIPMENT,
                filtro=flt,
                page_size=200,
            )
        )

    print("[IFS10-GET 2/5] Coletando Ordens de Serviço (WorkOrderSet) + 0800...")
    work_orders: list[dict[str, Any]] = []
    for idx, lote in enumerate(lotes_mch, start=1):
        flt = construir_filtro_lote_odata("MchCode", lote, data_campo="RegDate", data_inicio=data_inicio)
        wos_lote = cliente.coletar_paginado_get(
            "WorkOrderHandling.svc/WorkOrderSet",
            SELECT_WORK_ORDER,
            filtro=flt,
            orderby="RegDate desc",
            page_size=500,
        )
        work_orders.extend(wos_lote)
        print(f"   Lote OS {idx}/{len(lotes_mch)}: +{len(wos_lote)}")

    work_orders_0800 = cliente.coletar_paginado_get(
        "WorkOrderHandling.svc/WorkOrderSet",
        SELECT_WORK_ORDER,
        filtro=f"WorkTypeId eq '0800' and RegDate ge {data_inicio}T00:00:00Z",
        orderby="RegDate desc",
        page_size=500,
    )
    print(f"   OS 0800 desde {data_inicio}: {len(work_orders_0800)}")

    print("[IFS10-GET 3/5] Coletando Tarefas (JtTaskSet) nas 34 estações...")
    work_tasks: list[dict[str, Any]] = []
    for idx, lote in enumerate(lotes_mch, start=1):
        flt = construir_filtro_lote_odata("ActualObjectId", lote, data_campo="CreatedDate", data_inicio=data_inicio)
        t_lote = cliente.coletar_paginado_get(
            "WorkTaskHandling.svc/JtTaskSet",
            SELECT_WORK_TASK,
            filtro=flt,
            orderby="CreatedDate desc",
            page_size=500,
        )
        work_tasks.extend(t_lote)
        print(f"   Lote Tarefas {idx}/{len(lotes_mch)}: +{len(t_lote)}")

    measurements_rds: list[dict[str, Any]] = []
    if incluir_rds:
        print("[IFS10-GET 4/5] Coletando Medições de Campo RDS (MeasurementHistorySet)...")
        for idx, lote in enumerate(lotes_mch, start=1):
            flt = construir_filtro_lote_odata("MchCode", lote, data_campo="RegistrationDate", data_inicio=data_inicio)
            m_lote = cliente.coletar_paginado_get(
                "TechPortalMeasurementHandling.svc/MeasurementHistorySet",
                SELECT_MEAS_RDS,
                filtro=flt,
                orderby="ValuesSeq desc",
                page_size=500,
            )
            measurements_rds.extend(m_lote)
            print(f"   Lote RDS {idx}/{len(lotes_mch)}: +{len(m_lote)}")
    else:
        print("[IFS10-GET 4/5] Coleta RDS ignorada (--sem-rds).")

    # Deduplicação determinística por chave primária
    wo_unicas = {r["WoNo"]: r for r in work_orders if r.get("WoNo") is not None}
    wo08_unicas = {r["WoNo"]: r for r in work_orders_0800 if r.get("WoNo") is not None}
    tasks_unicas = {r["TaskSeq"]: r for r in work_tasks if r.get("TaskSeq") is not None}
    meas_unicas = {r["ValuesSeq"]: r for r in measurements_rds if r.get("ValuesSeq") is not None}

    payload = {
        "collected_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "source": "IFS10 OData v4 (100% HTTP GET)",
        "data_inicio": data_inicio,
        "mch_codes_solicitados": mch_codes,
        "totais": {
            "equipment": len(equipment),
            "work_orders": len(wo_unicas),
            "work_orders_0800": len(wo08_unicas),
            "work_tasks": len(tasks_unicas),
            "measurements_rds": len(meas_unicas),
        },
        "dictionaries": dictionaries,
        "equipment": equipment,
        "work_orders": sorted(wo_unicas.values(), key=lambda x: str(x.get("RegDate") or ""), reverse=True),
        "work_orders_0800": sorted(wo08_unicas.values(), key=lambda x: str(x.get("RegDate") or ""), reverse=True),
        "work_tasks": sorted(tasks_unicas.values(), key=lambda x: str(x.get("CreatedDate") or ""), reverse=True),
        "measurements_rds": sorted(meas_unicas.values(), key=lambda x: int(x.get("ValuesSeq") or 0), reverse=True),
    }

    arq_saida.parent.mkdir(parents=True, exist_ok=True)
    arq_saida.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[IFS10-GET 5/5] Snapshot salvo com sucesso em: {arq_saida}")
    print(f"               Resumo: {payload['totais']}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Coletor 100% GET das APIs IFS10 para Analise_ML_Alarmes_sistema_scada.")
    parser.add_argument("--data-inicio", default="2026-01-01", help="Data inicial ISO YYYY-MM-DD (padrão: 2026-01-01)")
    parser.add_argument("--sem-rds", action="store_true", help="Pula MeasurementHistorySet (baixa apenas OS + Tarefas)")
    parser.add_argument("--saida", type=Path, default=config.ARQ_IFS10_DADOS, help="Caminho do JSON de saída")
    args = parser.parse_args()

    if not validar_somente_get_em_projecoes():
        raise RuntimeError("Verificação de segurança falhou: método mutante detectado em projeção .svc.")

    usuario = os.environ.get("IFS_USER", "").strip() or input("Usuário IFS10 (ex.: FA ou usuario.estagio): ").strip()
    senha = os.environ.get("IFS_PASS", "") or getpass.getpass("Senha IFS10 (não será salva em disco): ")
    if not usuario or not senha:
        raise SystemExit("Usuário e senha são obrigatórios para autenticação OIDC.")

    cliente = ClienteIfs10Get(usuario=usuario, senha=senha)
    print("Autenticando sessão OIDC somente-leitura no IFS10...")
    cliente.autenticar()
    print("Sessão OIDC validada com sucesso!")
    coletar_snapshot_ifs10(
        cliente=cliente,
        data_inicio=args.data_inicio,
        incluir_rds=not args.sem_rds,
        arq_saida=args.saida,
    )


if __name__ == "__main__":
    main()
