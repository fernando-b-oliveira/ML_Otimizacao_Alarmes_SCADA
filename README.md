# 🧠 Pipeline de ML & Otimização de Alarmes Industriais (SCADA)

> **Status do Projeto:** Estudo exploratório e protótipo analítico em desenvolvimento (bases reais permanecem privadas). O objetivo é demonstrar a metodologia de investigação de causa raiz combinando telemetria, histórico de manutenção e variáveis climáticas.

> **Repositório de Portfólio (Higienizado):** Pipeline analítico e de Machine Learning com nomenclatura de ativos, estações e endpoints anonimizados.

---

## 🎯 Problema & Objetivo
Sistemas de telemetria **SCADA** frequentemente sofrem com *chattering* (alarmes falsos e oscilações repetitivas) causados por limites mal calibrados e variações climáticas não compensadas, gerando fadiga operacional. Este projeto aplica um pipeline reproduzível de **Ciência de Dados e Machine Learning** para cruzar:
1. Histórico anual de **14.700+ eventos de telemetria SCADA**
2. Ordens de manutenção corretiva obtidas via **API do ERP**
3. Séries meteorológicas horárias (**INMET** — temperatura, radiação, precipitação)

## 🧪 Arquitetura do Pipeline
- **Ingestão Somente Leitura (HTTP GET):** Coleta de limites e variáveis atuais via API SCADA + OS corretivas do ERP.
- **Engenharia de Atributos & Modelagem (`Scikit-Learn`):** Uso de `IsolationForest`, `DBSCAN`, `KMeans`, `MLPClassifier`, `LogisticRegression` e `TimeSeriesSplit` para separar alarmes associados a falhas reais de ruídos/oscilações.
- **Saída Acionável:** Plano de intervenção automatizado em Excel (`OpenPyXL` com gráficos e formatação condicional) recomendando novos limites (`Baixo`, `Alto`, histerese e prioridade) por estação e variável.

## 🛠️ Stack Tecnológica
- **Python:** `scikit-learn`, `pandas`, `numpy`, `openpyxl`, `requests`
