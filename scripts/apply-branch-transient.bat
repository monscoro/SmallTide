@echo off
setlocal
rem ============================================================================
rem apply-branch-transient.bat  -  Branch-Aenderungen nur transient uebernehmen
rem
rem Was es tut (kein Commit, kein Merge):
rem   1. Diff zwischen Merge-Base (main-Verzweigungspunkt) und Quell-Branch
rem      als Patch erzeugen
rem   2. Patch mit "git apply --3way" auf den aktuellen Branch anwenden
rem      (3-Way ist wichtig, wenn main seit der Basis auch an denselben
rem      Dateien gearbeitet hat - blinde Dateikopien wuerden das verlieren)
rem   3. Am Ende alles unstagen, sodass nur Working-Tree-Aenderungen bleiben
rem
rem Aufruf:
rem   scripts\apply-branch-transient.bat [branch] [exclude-pfad]
rem   branch         Quell-Branch (Standard: feat/chat-page)
rem   exclude-pfad   optional, z. B. tools/bench_run.py (immer mit / schreiben)
rem
rem Beispiel:
rem   scripts\apply-branch-transient.bat feat/chat-page tools/bench_run.py
rem
rem Alternativen, wenn man nur einzelne Commits will:
rem   git cherry-pick -n <commit>          (Commits ohne Commit uebernehmen)
rem   git checkout <branch> -- <dateien>   (ganze Dateien, staged!)
rem
rem Verwerfen danach:
rem   git restore .            (modifizierte Dateien zuruecksetzen)
rem   -- plus die mit ?? markierten neuen Dateien loeschen
rem ============================================================================

set "SRC=%~1"
if "%SRC%"=="" set "SRC=feat/chat-page"
if /i "%SRC%"=="--help" goto :usage
if /i "%SRC%"=="-h" goto :usage
set "EXCLUDE=%~2"

rem Zum Repo-Root wechseln (das Skript liegt in scripts\), damit Aufruf aus
rem jedem Verzeichnis bzw. per Doppelklick funktioniert.
if exist "%~dp0..\.git" cd /d "%~dp0.."

git rev-parse --is-inside-work-tree >nul 2>&1 || goto :fail_norepo
git rev-parse --verify --quiet "%SRC%^{commit}" >nul 2>&1 || goto :fail_nobranch

git rev-parse -q --verify MERGE_HEAD >nul 2>&1 && goto :fail_state
git rev-parse -q --verify CHERRY_PICK_HEAD >nul 2>&1 && goto :fail_state

git diff --cached --quiet
if errorlevel 1 goto :fail_staged

for /f "delims=" %%B in ('git rev-parse --abbrev-ref HEAD') do set "CUR=%%B"
for /f "delims=" %%B in ('git merge-base HEAD "%SRC%"') do set "BASE=%%B"
if "%BASE%"=="" goto :fail_nobase

echo Ziel-Branch: %CUR%
echo Quell-Branch: %SRC%  (Merge-Base: %BASE%)
if defined EXCLUDE echo Ausschluss: %EXCLUDE%

set "PATCH=%TEMP%\apply-branch-transient-%RANDOM%.patch"
set "FILES=%TEMP%\apply-branch-transient-files-%RANDOM%.txt"

if defined EXCLUDE (
    git diff %BASE%..%SRC% -- . ":(exclude)%EXCLUDE%" > "%PATCH%"
    git diff --name-only %BASE%..%SRC% -- . ":(exclude)%EXCLUDE%" > "%FILES%"
) else (
    git diff %BASE%..%SRC% -- . > "%PATCH%"
    git diff --name-only %BASE%..%SRC% -- . > "%FILES%"
)
if errorlevel 1 goto :fail_diff

for %%F in ("%PATCH%") do if %%~zF==0 goto :fail_empty

rem Abbruch, wenn eine betroffene Datei schon lokal geaendert ist -
rem sonst wuerden fremde Aenderungen mit uebernommen (und beim
rem spaeteren "git restore ." ggf. verloren gehen).
set "BAD="
for /f "usebackq delims=" %%F in ("%FILES%") do (
    git status --porcelain -- "%%F" | findstr . >nul && echo   bereits lokal geaendert: %%F && set "BAD=1"
)
if defined BAD goto :fail_dirty

echo Pruefe Patch ...
git apply --check --3way "%PATCH%"
if errorlevel 1 goto :fail_apply

echo Wende Patch an ...
git apply --3way "%PATCH%"
if errorlevel 1 goto :fail_apply

rem Bewusst unstagen: es soll nichts Committbares in der Staging-Area liegen.
git restore --staged .
if errorlevel 1 goto :fail_unstage

del "%PATCH%" "%FILES%" >nul 2>&1

echo.
echo Fertig - Aenderungen liegen nur im Working Tree, kein Commit erstellt.
echo Zum Verwerfen:  git restore .   und die mit ?? markierten neuen Dateien loeschen.
echo.
git status --short
exit /b 0

:usage
echo Aufruf: scripts\apply-branch-transient.bat [branch] [exclude-pfad]
echo   branch        Quell-Branch (Standard: feat/chat-page)
echo   exclude-pfad  optional auszuschliessender Pfad, z. B. tools/bench_run.py
exit /b 0

:fail_norepo
echo FEHLER: Kein Git-Repository (bitte aus dem Repo-Verzeichnis starten). 1>&2
exit /b 1

:fail_nobranch
echo FEHLER: Branch "%SRC%" nicht gefunden. 1>&2
exit /b 1

:fail_state
echo FEHLER: Ein Merge/Cherry-Pick ist gerade offen (MERGE_HEAD/CHERRY_PICK_HEAD). Erst beenden oder abbrechen. 1>&2
exit /b 1

:fail_staged
echo FEHLER: Es sind bereits Aenderungen gestaged. Das Skript unstaged am Ende alles - erst selbst committen/stashen. 1>&2
exit /b 1

:fail_nobase
echo FEHLER: Kein gemeinsamer Merge-Base mit "%SRC%" gefunden. 1>&2
exit /b 1

:fail_diff
echo FEHLER: git diff ist fehlgeschlagen. 1>&2
exit /b 1

:fail_empty
echo FEHLER: Der Diff ist leer - der Branch bringt gegen %CUR% nichts Neues. 1>&2
del "%PATCH%" "%FILES%" >nul 2>&1
exit /b 1

:fail_dirty
echo FEHLER: Oben gelistete Dateien sind schon lokal geaendert - Abbruch, nichts angewendet. 1>&2
del "%PATCH%" "%FILES%" >nul 2>&1
exit /b 1

:fail_apply
echo FEHLER: git apply ist fehlgeschlagen. Patch liegt unter: %PATCH% 1>&2
echo        Konflikte von Hand loesen: git diff / Datei bearbeiten, danach git restore --staged . 1>&2
exit /b 1

:fail_unstage
echo FEHLER: "git restore --staged ." ist fehlgeschlagen - bitte Status pruefen. 1>&2
exit /b 1
