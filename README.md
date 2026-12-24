# Generatore 3D da Schizzo & Webcam A4 (Python)

Strumento open-source in Python per trasformare schizzi 2D (`.jpg`, `.png`, `.svg`) o disegni su foglio millimetrato A4 inquadrati tramite webcam USB in modelli 3D solidi (`.stl`) lisci, simmetrici o asimmetrici, con misure reali in millimetri.

Ideale per prototipazione rapida, stampa 3D, modellismo e creazione di esche artificiali.

## Caratteristiche principali
- **Importazione da file:** supporta immagini `.jpg`, `.jpeg`, `.png` e tracciati vettoriali `.svg`.
- **Acquisizione da Webcam USB con calibrazione A4:** riconosce automaticamente i 4 angoli del foglio A4 (210x297 mm), raddrizza la prospettiva, filtra via la griglia arancione/rossa della carta millimetrata e calcola le dimensioni reali in millimetri.
- **Indicatori visivi Semaforo:** conferma in tempo reale l'aggancio del foglio A4, dello schizzo e delle eventuali sezioni trasversali, con scatto rapido tramite clic sinistro del mouse o tasto `SPAZIO`.
- **Sezioni trasversali verdi (opzionale):** consente di disegnare in verde linee di taglio verticali e sezioni trasversali sottostanti per modellare lo spessore asimmetrico (dorso/pancia) lungo la lunghezza dell'oggetto.
- **Controlli interattivi 3D (OpenGL):** cursori in tempo reale per *Spessore (mm)*, *Limite Max (mm)*, *Morbidezza* e *Bombatura*, calibrazione manuale in millimetri ed esportazione diretta in `.stl`.

## Installazione e avvio (Linux / Ubuntu)

1. Crea un ambiente virtuale e installa le dipendenze:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Avvia il programma:
```bash
python generatore_3d.py
```

*(Nota per sistemi Linux con dipendenze di sistema: assicurati di avere `zenity` installato per le finestre di dialogo di apertura/salvataggio file).*
