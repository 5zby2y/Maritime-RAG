"""Initialize or inspect the Maritime-RAG PostgreSQL schema.

python src/run.py database          Apply all pending SQL migrations (default).
python src/run.py database --init   Same as above; explicit initialization.
python src/run.py database --check  Inspect existing schema without changes.

Migration files under sql/ are immutable and named ``NNN_description.sql``.
Never edit an already-applied migration; add a new numbered migration instead.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import logging
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MIGRATION_DIR = PROJECT_ROOT / 'sql'
BUSINESS_TABLES = (
    'documents', 'document_assets', 'chunks', 'embedding_models',
    'embedding_runs', 'chunk_embeddings',
)
logger = logging.getLogger(__name__)


def _read_env(path: Path) -> dict[str, str]:
    """Read project configuration without printing credentials."""
    if not path.is_file():
        return {}
    settings: dict[str, str] = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export '):
            line = line[7:]
        if '=' not in line:
            continue
        key, value = line.split('=', 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = value.split(' #', 1)[0].rstrip()
        settings[key.strip()] = value
    return settings


@dataclass(frozen=True)
class DatabaseConfig:
    host: str
    port: int
    dbname: str
    user: str
    password: str = field(repr=False)
    connect_timeout: int = 10

    @classmethod
    def load(cls, env_file: str | Path | None = None) -> 'DatabaseConfig':
        settings = _read_env(Path(env_file) if env_file is not None else PROJECT_ROOT / '.env')
        for name in ('DB_HOST', 'DB_PORT', 'DB_NAME', 'DB_USER', 'DB_PASSWORD'):
            if name in os.environ:
                settings[name] = os.environ[name]
        missing = [name for name in ('DB_HOST', 'DB_NAME', 'DB_USER') if not settings.get(name)]
        if missing:
            raise ValueError('数据库配置缺少：' + ', '.join(missing))
        try:
            port = int(settings.get('DB_PORT', '5432'))
        except ValueError as exc:
            raise ValueError('DB_PORT 必须为整数') from exc
        if not 1 <= port <= 65535:
            raise ValueError('DB_PORT 超出有效范围')
        return cls(settings['DB_HOST'], port, settings['DB_NAME'],
                   settings['DB_USER'], settings.get('DB_PASSWORD', ''))

    def connect(self):
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError('缺少 psycopg：请运行 pip install -r requirements.txt') from exc
        return psycopg.connect(
            host=self.host,
            port=self.port,
            dbname=self.dbname,
            user=self.user,
            password=self.password,
            connect_timeout=self.connect_timeout,
            application_name='maritime-rag',
        )


def _migration_files() -> list[tuple[int, Path]]:
    files: list[tuple[int, Path]] = []
    for path in sorted(MIGRATION_DIR.glob('[0-9][0-9][0-9]_*.sql')):
        try:
            version = int(path.name.split('_', 1)[0])
        except ValueError as exc:
            raise RuntimeError(f'迁移文件名无效：{path.name}') from exc
        files.append((version, path))
    versions = [version for version, _ in files]
    if not files or len(set(versions)) != len(versions):
        raise RuntimeError('sql/ 中没有有效迁移文件或迁移版本重复')
    return files


def initialize_database(config: DatabaseConfig | None = None) -> dict[str, Any]:
    """Apply every pending immutable migration in ascending version order."""
    from psycopg import sql

    config = config or DatabaseConfig.load()
    migrations = _migration_files()
    with config.connect() as connection:
        with connection.cursor() as cursor:
            cursor.execute('SELECT pg_advisory_xact_lock(%s)', (7181945601,))
            cursor.execute('CREATE EXTENSION IF NOT EXISTS vector')
            cursor.execute(
                "SELECT n.nspname FROM pg_extension e "
                "JOIN pg_namespace n ON n.oid=e.extnamespace WHERE e.extname='vector'"
            )
            extension_schema = cursor.fetchone()[0]
            cursor.execute('CREATE SCHEMA IF NOT EXISTS maritime_rag')
            cursor.execute(
                sql.SQL('SET LOCAL search_path TO maritime_rag, {}, pg_catalog').format(
                    sql.Identifier(extension_schema)
                )
            )
            cursor.execute('''CREATE TABLE IF NOT EXISTS maritime_rag.schema_migrations (
                version integer PRIMARY KEY,
                checksum text NOT NULL,
                applied_at timestamptz NOT NULL DEFAULT now()
            )''')
            cursor.execute('SELECT version, checksum FROM maritime_rag.schema_migrations ORDER BY version')
            applied = dict(cursor.fetchall())
            known = {version for version, _ in migrations}
            unknown = sorted(set(applied) - known)
            if unknown:
                raise RuntimeError('数据库含代码未知的迁移版本：' + ', '.join(map(str, unknown)))

            for version, path in migrations:
                source = path.read_text(encoding='utf-8')
                checksum = hashlib.sha256(source.encode('utf-8')).hexdigest()
                existing = applied.get(version)
                if existing is not None:
                    if existing != checksum:
                        raise RuntimeError(
                            f'已应用的迁移 {path.name} 被修改；请新增迁移版本，不要覆盖历史 SQL'
                        )
                    continue
                cursor.execute(source, prepare=False)
                cursor.execute(
                    'INSERT INTO maritime_rag.schema_migrations(version,checksum) VALUES (%s,%s)',
                    (version, checksum),
                )
                logger.info('已应用数据库迁移：%s', path.name)
    return inspect_database(config)


def inspect_database(config: DatabaseConfig | None = None) -> dict[str, Any]:
    config = config or DatabaseConfig.load()
    with config.connect() as connection:
        with connection.cursor() as cursor:
            cursor.execute('SET TRANSACTION READ ONLY')
            cursor.execute("SELECT extversion FROM pg_extension WHERE extname='vector'")
            vector = cursor.fetchone()
            cursor.execute(
                "SELECT tablename FROM pg_tables "
                "WHERE schemaname='maritime_rag' ORDER BY tablename"
            )
            tables = [row[0] for row in cursor.fetchall()]
            cursor.execute(
                "SELECT indexname FROM pg_indexes "
                "WHERE schemaname='maritime_rag' ORDER BY indexname"
            )
            indexes = [row[0] for row in cursor.fetchall()]
            cursor.execute('''SELECT format_type(a.atttypid,a.atttypmod)
                FROM pg_attribute a
                JOIN pg_class c ON c.oid=a.attrelid
                JOIN pg_namespace n ON n.oid=c.relnamespace
                WHERE n.nspname='maritime_rag' AND c.relname='chunk_embeddings'
                  AND a.attname='embedding' AND NOT a.attisdropped''')
            dimension = cursor.fetchone()
            cursor.execute('''SELECT 1 FROM information_schema.columns
                WHERE table_schema='maritime_rag' AND table_name='chunks'
                  AND column_name='search_tsv' ''')
            lexical_column = cursor.fetchone() is not None
    missing = sorted(set(BUSINESS_TABLES) - set(tables))
    lexical_ready = lexical_column and 'chunks_search_tsv_gin_idx' in indexes
    return {
        'tables': tables,
        'missing_tables': missing,
        'indexes': indexes,
        'vector_extension': vector[0] if vector else None,
        'embedding_type': dimension[0] if dimension else None,
        'lexical_ready': lexical_ready,
        'ready': (
            not missing
            and dimension is not None
            and dimension[0] == 'vector(1024)'
            and 'chunk_embeddings_hnsw_idx' in indexes
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--init', action='store_true', help='创建/升级 PostgreSQL 表与索引（默认）')
    action.add_argument('--check', action='store_true', help='只检查现有表结构')
    parser.add_argument('--env-file', type=Path, default=PROJECT_ROOT / '.env')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    try:
        config = DatabaseConfig.load(args.env_file)
        result = inspect_database(config) if args.check else initialize_database(config)
        logger.info('业务表：%s', ', '.join(name for name in BUSINESS_TABLES if name in result['tables']))
        logger.info(
            '向量列：%s | pgvector=%s | lexical=%s | ready=%s',
            result['embedding_type'], result['vector_extension'],
            result.get('lexical_ready'), result['ready'],
        )
        if not result['ready']:
            logger.error(
                '数据库结构不完整；缺少表：%s',
                ', '.join(result['missing_tables']) or '请检查向量列或索引',
            )
            raise SystemExit(1)
    except Exception as exc:
        # Never echo connection strings or passwords from driver errors.
        logger.error('数据库操作失败：%s', type(exc).__name__)
        if isinstance(exc, (ValueError, RuntimeError)):
            logger.error('%s', exc)
        else:
            logger.error('请检查 PostgreSQL 服务、连接配置、权限和 pgvector 扩展。')
        raise SystemExit(1) from exc


if __name__ == '__main__':
    main()
