#!/bin/sh

# Avvia ollama serve in background
ollama serve &

# Aspetta che il server sia pronto
echo "Attendo che Ollama sia pronto..."
sleep 5

# Verifica che il server sia attivo
until ollama list > /dev/null 2>&1; do
    echo "Ollama non ancora pronto, attendo..."
    sleep 2
done

echo "Ollama è pronto! Inizio download modello qwen2.5:0.5b"
ollama pull qwen2.5:0.5b
echo "Download completato!"

# Mantiene il container attivo aspettando il processo in background
wait