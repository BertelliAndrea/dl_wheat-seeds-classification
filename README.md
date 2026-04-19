# Classificazione Seeds: confronto tra ML classico e Deep Learning

## Scopo del progetto
L'obiettivo del progetto non era "trovare il modello migliore" in assoluto, ma capire come cambia il comportamento dei modelli quando il problema è lo stesso e la valutazione è rigorosa.

Ho lavorato su un task di classificazione multiclasse (3 classi) e ho confrontato:
- modelli di Machine Learning classico (Logistic Regression, SVM RBF, Random Forest)
- un modello Deep Learning (MLP)

La domanda di fondo è: su un dataset tabellare piccolo e pulito, il deep learning porta davvero un vantaggio rispetto a ad un approccio classico ML?

---

## Dataset: cosa contiene e perché è adatto
Il dataset usato è `4_wheatseeds.csv`.

### Struttura
- Campioni: **210**
- Feature numeriche: **7**
- Target: `Type`
- Classi: **A, B, C**
- Distribuzione: **bilanciata** (70 campioni per classe)

Feature disponibili:
- `Area`
- `Perimeter`
- `Compactness`
- `KernelLength`
- `KernelWidth`
- `AsymmetryCoeff`
- `KernelGroove`

---

## Scelta metodologica chiave: perché 5-fold cross-validation stratificata
Ho scelto **StratifiedKFold (5 fold)** invece di una singola split train/test.

### Motivazioni pratiche
1. Con 210 campioni, una singola split può essere troppo dipendente dal caso.
2. Con la k-fold, ogni campione viene testato almeno una volta, quindi la stima è più stabile.
3. La stratificazione mantiene costante la proporzione delle classi in ogni fold.
4. Tutti i modelli sono valutati sugli stessi fold, quindi il confronto è equo.

---

## Pipeline del progetto
Il flusso principale è in `main.py`:

1. Caricamento del dataset e label encoding (`Type -> 0/1/2`)
2. Split con `StratifiedKFold(n_splits=5)`
3. Standardizzazione delle feature (dove necessario)
4. Training modelli classici + training MLP per ogni fold
5. Valutazione su test fold
6. Aggregazione finale metriche e ranking per Macro-F1

---

## Approccio 1: Machine Learning classico
Implementazione: `train_non_deep.py`

Modelli usati:
- Logistic Regression (`max_iter=2000`)
- SVM RBF (`C=1.0`, `gamma='scale'`)
- Random Forest (`n_estimators=200`)

### Scelte e motivazioni
- **Logistic Regression**: è stata adottata come baseline lineare, in quanto fornisce un termine di confronto semplice, interpretabile e metodologicamente solido.
- **SVM con kernel RBF**: è stata inclusa per modellare relazioni non lineari tra le feature, risultando particolarmente adatta a problemi di classificazione su dati tabellari.
- **Random Forest**: è stata considerata come metodo ensemble basato su alberi decisionali, utile per catturare interazioni tra variabili e offrire un confronto con approcci lineari e kernel-based.

### Preprocessing
- Logistic Regression e SVM lavorano su dati scalati (`StandardScaler`).
- Random Forest usa dati raw (gli alberi non richiedono scaling).

---

## Approccio 2: Deep Learning (MLP)
Implementazione: `train_deep.py`

Architettura:
- Input (7 feature)
- Dense(64, ReLU) + Dropout(0.5)
- Dense(32, ReLU) + Dropout(0.5)
- Output Softmax (3 classi)

Training:
- Optimizer: Adam
- Loss: sparse categorical crossentropy
- Validation interna al fold (20%) con `StratifiedShuffleSplit`
- EarlyStopping su `val_loss` (patience=10)
- Batch size: 16, max 300 epoche

### Perché questa MLP e non una rete più grande
Su dataset piccoli, reti troppo complesse tendono a memorizzare. Ho scelto una MLP relativamente compatta, con dropout ed early stopping, per privilegiare la generalizzazione.

---

## Metriche usate e criterio di confronto
Per ogni fold e modello calcolo:
- Accuracy
- Macro-F1
- Confusion Matrix

Poi aggrego su 5 fold (media e deviazione standard).

### Perché Macro-F1 è metrica principale
L'accuracy da sola può nascondere errori su singole classi. La Macro-F1 valuta tutte le classi in modo uniforme, quindi è più adatta per il ranking finale in un problema multiclasse.

---

## Prove eseguite sugli iperparametri
Durante lo sviluppo ho eseguito alcuni test sugli iperparametri e ho salvato i risultati in `results/metrics_history.csv`.
Di seguito riporto i risultati più significativi, usando come metrica principale la Macro-F1 media su 5 fold.

### Esperimento 1: sensibilità della SVM su `C`
- Configurazione base: kernel `rbf`, `gamma='scale'`
- Valori testati: `C = [0.1, 1, 10]`
- Obiettivo: capire quanto cambia il trade-off tra regolarizzazione e aderenza al training set.

Risultati ottenuti:
- `C=0.1` -> Macro-F1 `0.9234 ± 0.0534`
- `C=1.0` -> Macro-F1 `0.9233 ± 0.0465`
- `C=10` -> Macro-F1 `0.9324 ± 0.0286` (migliore)

Commento: nel mio caso `C=10` è la scelta migliore, con performance media più alta e variabilità più bassa.

### Esperimento 2: effetto del dropout nella MLP
- Configurazione base MLP: 64 -> 32 neuroni
- Valori testati: `dropout = [0.3, 0.5]`
- Obiettivo: misurare l'effetto della regolarizzazione sulla generalizzazione.

Risultati ottenuti:
- `dropout=0.3` -> Macro-F1 `0.9282 ± 0.0504`
- `dropout=0.5` -> Macro-F1 tra `0.9130` e `0.9282` a seconda del run

Commento: non emerge un vantaggio netto tra `0.3` e `0.5`; la MLP mostra una certa variabilità tra esecuzioni.

### Esperimento 3: profondità della Random Forest
- Valori testati: `max_depth = [None, 5, 10]` con `n_estimators=200`
- Obiettivo: osservare il compromesso tra complessità del modello e robustezza.

Risultati ottenuti:
- `max_depth=None` -> Macro-F1 `0.9134 ± 0.0405`
- `max_depth=5` -> Macro-F1 `0.9134 ± 0.0405`
- `max_depth=10` -> Macro-F1 `0.9134 ± 0.0405`

Commento: su questo dataset la variazione di `max_depth` non cambia in modo sostanziale il risultato della Random Forest.

## Sintesi risultati
Sintesi finale dei test:
- migliore configurazione provata: **SVM RBF con `C=10`**
- baseline molto forte e stabile: **Logistic Regression** (`Macro-F1 0.9282 ± 0.0504`)
- **Deep MLP** competitivo ma più sensibile alla variabilità del training

---

## Struttura file
- `main.py`: orchestrazione completa dell'esperimento
- `train_non_deep.py`: modelli classici
- `train_deep.py`: modello MLP
- `4_wheatseeds.csv`: dataset
- `requirements.txt` / `Pipfile`: dipendenze
- `results`: contiene i risultati in .csv e le confusion_matrix in .json
