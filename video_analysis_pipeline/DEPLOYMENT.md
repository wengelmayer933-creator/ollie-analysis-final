# Deployment Guide - Video Analysis Pipeline

This project is fully Dockerized and ready for deployment on any server with Docker and Docker Compose installed.

## Prerequisites
- Docker
- Docker Compose

## Deployment Steps

1. **Copy Files to Server**
   Zip the `video_analysis_pipeline` folder and upload it to your server, or use git to clone it.

2. **Configuration**
   The project is configured to use `http://worker:8000/process` as the worker URL within the Docker network. This is defined in `docker-compose.yml`.

3. **Start the Application**
   Navigate to the project root and run:
   ```bash
   docker-compose up -d --build
   ```

4. **Access the Web Interface**
   The application will be available at `http://your-server-ip:8080`.

## Files Structure
- `/web`: The FastAPI web server providing the user interface.
- `/worker`: The processing unit containing the logic synchronized with `pipeline_current.ipynb`.
- `/results`: A shared volume where processed videos and intermediate data are stored.

## Maintenance
To view logs:
```bash
docker-compose logs -f
```

To stop the application:
```bash
docker-compose down
```
