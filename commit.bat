@echo off
chcp 65001 >nul
git add .
set /p msg=Введите сообщение коммита: 
git commit -m "%msg%"
git push
pause