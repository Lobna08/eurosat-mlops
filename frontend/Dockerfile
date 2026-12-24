# =============================================================================
# Image du frontend EuroSAT (React + Vite), servie par nginx.
# Multi-stage : le stage `build` (Node) produit dist/ ; le stage `runtime`
# (nginx) ne contient que dist/ et la configuration, sans Node ni node_modules.
# Les images de la galerie (public/examples) sont incluses par le build.
# nginx relaie /api vers le service `api` de docker-compose (nginx.conf).
# =============================================================================

# Meme version majeure de Node que la CI (ci-tests.yml : node-version "26")
FROM node:26-alpine AS build

WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build


FROM nginx:1.30.9-alpine AS runtime

LABEL description="Frontend EuroSAT (React + Vite, servi par nginx)"

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html

EXPOSE 80
