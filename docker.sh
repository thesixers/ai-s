docker run \
    -p 8000:8000 \
    --name ais_server \
    -v /home/genesix/Documents/workspace/ais/ai.json:/app/ai.json:ro \
    --env-file /home/genesix/Documents/workspace/ais/.env \
    ais-server:1.0