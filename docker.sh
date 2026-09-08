docker run \
    -p 8000:8000 \
    --name ais_server \
    -v ./ai.json:/app/ai.json:ro \
    --env-file ./.env \
    hkai-ai:latest