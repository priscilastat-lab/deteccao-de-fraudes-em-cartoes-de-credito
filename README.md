# 💳 Detecção de Fraudes em Cartões de Crédito com Machine Learning

## 📌 Sobre o projeto

Este projeto tem como objetivo desenvolver e comparar modelos de Machine Learning para identificar possíveis fraudes em transações com cartões de crédito.

O estudo utiliza uma base de dados pública que apresenta um forte desbalanceamento entre transações legítimas e fraudulentas. Por esse motivo, foram avaliadas diferentes métricas de classificação, com atenção especial à identificação da classe minoritária (fraudes).

O projeto foi desenvolvido em Python, utilizando bibliotecas de análise de dados, visualização e Machine Learning.

## 🎯 Objetivos

- Explorar e compreender a base de dados.
- Identificar o desbalanceamento entre as classes.
- Preparar os dados para treinamento dos modelos.
- Desenvolver e comparar diferentes algoritmos de classificação.
- Avaliar o desempenho utilizando Precision, Recall, F1-score e outras métricas.
- Investigar o impacto da alteração do threshold na identificação de fraudes.
- Interpretar as previsões utilizando Feature Importance e SHAP.

## 📊 Base de dados

Foi utilizada uma base pública de transações com cartões de crédito, disponibilizada pelo Kaggle e hospedada pelo TensorFlow. A base é carregada diretamente pelo notebook.

**Fonte dos dados:** [Credit Card Fraud Dataset](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)

A base possui:

- 284.807 transações.
- 31 colunas.
- 284.315 transações legítimas (classe 0).
- 492 transações fraudulentas (classe 1).

As variáveis V1 a V28 foram transformadas previamente pela técnica PCA. A variável `Amount` representa o valor da transação, e `Class` indica se ela é normal ou fraudulenta.

A classe fraudulenta representa aproximadamente 0,17% do total, caracterizando um problema de classificação altamente desbalanceado.

## 🛠️ Tecnologias e bibliotecas

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Google Colab

## 🤖 Etapas do projeto

### 1. Análise exploratória dos dados

- Visualização da estrutura da base.
- Análise das variáveis.
- Identificação do desbalanceamento entre as classes.
- Visualização da distribuição das transações.

### 2. Preparação dos dados

- Transformação logarítmica da variável `Amount`, criando `Amount_log`.
- Separação das variáveis explicativas e da variável-alvo.
- Divisão estratificada dos dados em treinamento e teste.
- Padronização das variáveis para os modelos que necessitam desse procedimento.

### 3. Desenvolvimento dos modelos

Foram desenvolvidos e avaliados três algoritmos:

- **Regressão Logística:** utilizada como modelo inicial de referência.
- **Random Forest:** modelo baseado na combinação de árvores de decisão, utilizando balanceamento de classes.
- **XGBoost:** modelo baseado em Gradient Boosting, utilizando ajuste do peso da classe fraudulenta.

Também foi utilizado GridSearchCV para otimização de hiperparâmetros da Regressão Logística.

### 4. Avaliação dos modelos

Foram utilizadas as seguintes métricas:

- **Precision:** proporção das transações classificadas como fraude que realmente eram fraudulentas.
- **Recall:** proporção das fraudes reais que foram identificadas pelo modelo.
- **F1-score:** média harmônica entre Precision e Recall.
- **Accuracy:** proporção total de classificações corretas.
- **ROC AUC:** capacidade de discriminação entre as classes.
- **Average Precision:** resumo do desempenho da curva Precision-Recall.

### 5. Ajuste do threshold

Foi realizado um experimento exploratório com threshold 0,3 no XGBoost e, posteriormente, uma avaliação com conjunto de validação para escolher o limiar final.

O threshold 0,4 foi selecionado considerando a prioridade de identificar fraudes, mesmo com a possibilidade de gerar mais falsos positivos.

### 6. Interpretabilidade

Foram utilizadas duas abordagens para compreender as decisões do Random Forest:

- **Feature Importance:** identificação das variáveis mais importantes para o modelo.
- **SHAP:** análise da contribuição das variáveis para as previsões.

## 📈 Resultados

### Comparação dos modelos com threshold 0,5

Os resultados abaixo correspondem à classe fraudulenta (classe 1), no conjunto de teste.

| Modelo | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Regressão Logística | 83,12% | 65,31% | 73,14% |
| Random Forest | 96,10% | 75,51% | 84,57% |
| XGBoost | 55,48% | 87,76% | 67,98% |

O Random Forest apresentou o maior F1-score e a maior Precision, enquanto o XGBoost apresentou o maior Recall.

### Resultado do XGBoost com threshold 0,4

Após a escolha do threshold utilizando o conjunto de validação, o modelo final apresentou os seguintes resultados no conjunto de teste:

| Métrica | Resultado |
|---|---:|
| Precision | 49,43% |
| Recall | 87,76% |
| F1-score | 63,24% |
| Accuracy | 99,82% |

O modelo identificou 86 das 98 fraudes presentes no conjunto de teste, deixando de identificar 12. Também classificou incorretamente 88 transações normais como suspeitas.

## 📝 Conclusão

Os experimentos demonstraram que diferentes modelos apresentam vantagens distintas na detecção de fraudes.

O Random Forest apresentou o melhor resultado em F1-score e Precision entre os modelos avaliados com threshold padrão de 0,5. Já o XGBoost apresentou maior Recall, demonstrando maior capacidade de identificar transações fraudulentas.

O ajuste do threshold mostrou como a alteração do limiar influencia a relação entre a identificação de fraudes e a quantidade de falsos positivos.

As análises de Feature Importance e SHAP também permitiram investigar quais variáveis tiveram maior influência nas previsões do Random Forest.

Como limitação, os resultados foram obtidos em uma base de dados específica e não garantem o mesmo desempenho em aplicações reais. Um sistema em produção exigiria validações adicionais, monitoramento e avaliação contínua com dados atualizados.

## 🔄 Diferenças em relação à abordagem apresentada pela Expert

Durante o desenvolvimento do projeto, foram realizados experimentos que ampliaram a abordagem inicialmente apresentada pela Expert.

Entre as principais diferenças, destacam-se:

- **Random Forest com profundidade limitada:** além do modelo original, foi avaliada uma versão com `max_depth=10`, permitindo observar como a limitação da profundidade das árvores influencia os resultados.
- **Ajuste do peso das classes no XGBoost:** foi utilizado `scale_pos_weight` para considerar o desbalanceamento entre transações normais e fraudulentas.
- **Otimização da Regressão Logística:** foi aplicado GridSearchCV para testar diferentes combinações de hiperparâmetros, utilizando Recall como critério de avaliação.
- **Avaliação do threshold com validação:** foram testados diferentes limiares em um conjunto de validação, permitindo escolher o threshold 0,4 antes da avaliação final no conjunto de teste.
- **Comparação mais ampla dos modelos:** foram analisadas diferentes métricas, matrizes de confusão e curvas ROC e Precision-Recall para compreender melhor os resultados.

Esses experimentos permitiram aprofundar a análise do problema e compreender como diferentes escolhas de modelagem e avaliação podem influenciar a detecção de fraudes.

## 🚀 Como executar o projeto

1. Acesse o notebook disponível neste repositório.
2. Abra o arquivo no Google Colab.
3. Execute as células na ordem apresentada.
4. A base de dados será carregada diretamente pelo link público utilizado no notebook.

Não é necessário adicionar o arquivo CSV ao repositório.

## 📁 Estrutura do repositório

```text
deteccao-de-fraudes-em-cartoes-de-credito/
│
├── README.md
│
└── deteccao_de_fraudes_cartao_credito.ipynb
```

## 🎓 Aprendizados

Este projeto permitiu praticar etapas importantes de um fluxo de Machine Learning, desde a exploração e preparação dos dados até o treinamento, comparação, avaliação e interpretação de modelos de classificação.

Também permitiu compreender melhor os desafios de trabalhar com dados desbalanceados e a importância de escolher métricas adequadas ao objetivo do problema.

## 👩‍💻 Autoria

Projeto desenvolvido como parte dos meus estudos em Machine Learning e Ciência de Dados.
