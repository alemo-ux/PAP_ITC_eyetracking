"""Copia los videos con mirada (pantalla_mirada.mp4) a una carpeta de Google Drive.

Funciona con Google Drive para escritorio: esa aplicación crea una unidad en
Windows (por ejemplo G:\\Mi unidad) y sube automáticamente lo que se copia ahí.
Este módulo solo copia archivos; no usa credenciales ni la API de Google.

Solo se copia el video con mirada. pantalla.avi, CSV, JSON e imágenes se quedan
únicamente en la computadora.

Configuración (config.json, junto a app.py; no se sube a GitHub):
    {"carpeta_drive": "G:\\\\Mi unidad\\\\PAP_eyetracking_videos"}

Uso desde PowerShell (o con subir_drive.bat):
    .\\.venv\\Scripts\\python.exe drive_sync.py --configurar
        -> busca la unidad de Google Drive y crea config.json.
    .\\.venv\\Scripts\\python.exe drive_sync.py
        -> copia los videos que todavía no estén en Drive.
"""
import argparse
import json
import os
import shutil
import string
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
CONFIG = BASE / 'config.json'
SUBCARPETA = 'PAP_eyetracking_videos'
REGISTRO = 'drive.json'          # se guarda en la carpeta de cada tarea
VIDEOS = ('pantalla_mirada.mp4', 'pantalla_mirada.avi')


def load_config(path=CONFIG):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def drive_folder(path=CONFIG):
    """Carpeta destino o None si no está configurada."""
    value = (load_config(path).get('carpeta_drive') or '').strip()
    return Path(value) if value else None


def detect_drive_root():
    """Busca 'Mi unidad' / 'My Drive' de Google Drive para escritorio en Windows."""
    if os.name != 'nt':
        return None
    for letter in string.ascii_uppercase[3:]:
        for name in ('Mi unidad', 'My Drive'):
            candidate = Path(f'{letter}:\\') / name
            try:
                if candidate.is_dir():
                    return candidate
            except OSError:
                continue
    return None


def find_video(task_folder):
    for name in VIDEOS:
        p = Path(task_folder) / name
        if p.exists():
            return p
    return None


def destination_for(task_folder, dest_root):
    """<destino>/<sesión>/<tarea>.mp4 (los nombres ya traen fecha y hora)."""
    task_folder = Path(task_folder)
    video = find_video(task_folder)
    return Path(dest_root) / task_folder.parent.name / (task_folder.name + video.suffix)


def copy_video(task_folder, dest_root=None, force=False):
    """Copia el video de una tarea. Devuelve un dict con 'estado':
    copiado | ya_estaba | sin_video | sin_configurar | no_disponible."""
    task_folder = Path(task_folder)
    dest_root = Path(dest_root) if dest_root else drive_folder()
    if dest_root is None:
        return {'estado': 'sin_configurar'}
    video = find_video(task_folder)
    if video is None:
        return {'estado': 'sin_video'}
    # La raíz (p. ej. G:\Mi unidad) debe existir: si Drive no está abierto no se crea nada en C:.
    anchor = dest_root.parent if not dest_root.exists() else dest_root
    if not anchor.exists():
        return {'estado': 'no_disponible', 'destino': str(dest_root)}
    target = destination_for(task_folder, dest_root)
    if not force and target.exists() and target.stat().st_size == video.stat().st_size:
        _write_log(task_folder, target, video)
        return {'estado': 'ya_estaba', 'destino': str(target)}
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.copiando')
    shutil.copy2(video, partial)
    os.replace(partial, target)   # Drive ve el archivo completo de una sola vez
    _write_log(task_folder, target, video)
    return {'estado': 'copiado', 'destino': str(target)}


def _write_log(task_folder, target, video):
    (Path(task_folder) / REGISTRO).write_text(json.dumps({
        'copiado_utc': datetime.now(timezone.utc).isoformat(),
        'origen': video.name, 'destino': str(target), 'bytes': video.stat().st_size,
        'nota': 'Copiado a la carpeta de Google Drive para escritorio; la subida la hace Drive.'},
        ensure_ascii=False, indent=2), encoding='utf-8')


def pending_tasks(results=BASE / 'resultados'):
    """Tareas con video que todavía no tienen registro de copia."""
    for folder in sorted({p.parent for name in VIDEOS for p in Path(results).rglob(name)}):
        if not (folder / REGISTRO).exists():
            yield folder


def configure():
    root = detect_drive_root()
    if root is None:
        print('No se encontró Google Drive para escritorio (unidad con "Mi unidad" o "My Drive").\n'
              'Instálalo e inicia sesión, o crea config.json a mano (ver config.ejemplo.json).')
        return False
    target = root / SUBCARPETA
    target.mkdir(exist_ok=True)
    CONFIG.write_text(json.dumps({'carpeta_drive': str(target)}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Listo. Los videos se copiarán a:\n  {target}\nPara usar otra carpeta, edita config.json.')
    return True


def main():
    parser = argparse.ArgumentParser(description='Copia los videos con mirada a Google Drive.')
    parser.add_argument('--configurar', action='store_true', help='detectar Google Drive y crear config.json')
    parser.add_argument('--todos', action='store_true', help='volver a revisar también las tareas ya copiadas')
    args = parser.parse_args()
    if args.configurar:
        configure()
        return
    dest = drive_folder()
    if dest is None:
        print('Falta config.json. Ejecuta primero: subir_drive.bat --configurar')
        return
    tasks = ({p.parent for name in VIDEOS for p in (BASE / 'resultados').rglob(name)}
             if args.todos else set(pending_tasks()))
    if not tasks:
        print('No hay videos pendientes.')
    for folder in sorted(tasks):
        try:
            res = copy_video(folder, dest)
        except OSError as exc:
            res = {'estado': f'error: {exc}'}
        print(f"{folder.parent.name}/{folder.name}: {res['estado']}")
        if res['estado'] == 'no_disponible':
            print('  Google Drive no está disponible. Abre Google Drive para escritorio y vuelve a intentar.')
            break


if __name__ == '__main__':
    main()
