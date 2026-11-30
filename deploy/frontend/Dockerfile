# 由 Nginx 托管本机 npm 生成的 TalkMate 前端产物。
FROM nginx:stable-alpine
COPY default.conf /etc/nginx/conf.d/default.conf
COPY dist/ /usr/share/nginx/html/
