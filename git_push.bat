@echo off
chcp 65001 > nul
cd /d "%~dp0"

echo ==========================================
echo  Git 自動更新を開始します
echo ==========================================

:: 変更状況の確認
git status -s

:: 全変更をステージング
git add .

:: 日時入りのコミットメッセージを作成
set DT=%date:~0,4%-%date:~5,2%-%date:~8,2%_%time:~0,2%:%time:~3,2%
set DT=%DT: =0%
git commit -m "Update chiho app & data (%DT%)"

:: リモートへプッシュ（ブランチが master の場合は main を master に変更）
git push origin main

echo.
if %errorlevel% equ 0 (
    echo [成功] GitHubへのプッシュが完了しました！
) else (
    echo [エラー] プッシュに失敗しました。上記のメッセージを確認してください。
)
pause