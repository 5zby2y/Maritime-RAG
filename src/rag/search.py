"""Search the current ready PostgreSQL/pgvector corpus with local BGE-M3.

python src/run.py search "How do ships respond to typhoons?" --top-k 5
python src/rag/search.py                       Interactive queries (also in PyCharm).
API: with SearchEngine() as engine: response = engine.search(query)
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime


import argparse
import hashlib
import json
import logging
import math
from time import perf_counter
from typing import Any

import numpy as np
from psycopg import sql
from psycopg.rows import dict_row

from database import DatabaseConfig, PROJECT_ROOT
from embeddings import QueryEncoder
from source_paths import resolve_source

logger = logging.getLogger(__name__)
CONTENT_TYPES = ('text', 'table', 'figure')


def _validate_query(query: str, top_k: int, content_type: str | None,
                    document_id: str | None, source_file: str | None,
                    min_score: float | None, mode: str) -> None:
    if not isinstance(query, str) or not query.strip() or '\x00' in query:
        raise ValueError('查询必须是非空文本，且不能包含 NUL 字符')
    if type(top_k) is not int or not 1 <= top_k <= 1000:
        raise ValueError('top_k 必须是 1 到 1000 的整数')
    if content_type is not None and content_type not in CONTENT_TYPES:
        raise ValueError('content_type 必须是 text、table 或 figure')
    for name, value in (('document_id', document_id), ('source_file', source_file)):
        if value is not None and (not isinstance(value, str) or not value.strip() or '\x00' in value):
            raise ValueError(f'{name} 必须是非空文本，且不能包含 NUL 字符')
    if min_score is not None and (isinstance(min_score, bool) or
            not isinstance(min_score, (int, float)) or not math.isfinite(min_score)
            or not -1 <= min_score <= 1):
        raise ValueError('min_score 必须在 -1 到 1 之间')
    if mode not in ('exact', 'hnsw'):
        raise ValueError('mode 必须是 exact 或 hnsw')


def _vector_literal(value: Any) -> str:
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (1024,) or not np.all(np.isfinite(vector)):
        raise ValueError('查询向量必须是有限数值的 1024 维向量')
    norm = float(np.linalg.norm(vector.astype(np.float64)))
    if not .99 <= norm <= 1.01:
        raise ValueError('查询向量未归一化')
    return '[' + ','.join(str(float(item)) for item in vector) + ']'


def _validate_run(run: dict) -> dict:
    manifest = run['manifest']
    if not isinstance(manifest, dict):
        raise ValueError('当前批次 manifest 无效')
    identity = manifest.get('model_identity')
    model_id = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if (not isinstance(identity, dict) or identity != run['model_identity']
            or model_id != run['model_id'] or model_id != manifest.get('cache_namespace')):
        raise ValueError('当前批次与数据库模型身份不一致')
    if (manifest.get('rows') != run['expected_rows'] or manifest.get('dimension') != 1024
            or manifest.get('dtype') != 'float32' or manifest.get('normalized') is not True
            or manifest.get('metric') != 'inner_product'
            or run['dimension'] != 1024 or run['normalized'] is not True
            or run['metric'] != 'inner_product'
            or run['chunks_sha256'] != manifest.get('chunks_sha256')
            or run['vectors_sha256'] != manifest.get('vectors_sha256')
            or run['embedding_version'] != manifest.get('embedding_version')):
        raise ValueError('当前批次的行数、模型配置或文件校验记录不一致')
    if not isinstance(manifest.get('config'), dict):
        raise ValueError('当前批次缺少查询编码配置，请重新生成并导入向量')
    return manifest


def _nearest(cursor, run: dict, vector: str, top_k: int, *, mode: str,
             content_type: str | None, document_id: str | None,
             source_file: str | None) -> list[dict]:
    conditions = ['e.run_id = %(run_id)s', 'e.model_id = %(model_id)s']
    params = {'run_id': run['run_id'], 'model_id': run['model_id'],
              'vector': vector, 'top_k': top_k}
    for column, name, value in (('c.content_type', 'content_type', content_type),
                                ('c.document_id', 'document_id', document_id),
                                ('d.source_file', 'source_file', source_file)):
        if value is not None:
            conditions.append(f'{column} = %({name})s')
            params[name] = value
    where = ' AND '.join(conditions)
    # Materializing the filtered corpus prevents the global HNSW index from
    # silently making exact mode approximate or dropping filtered neighbors.
    filtered = f'''SELECT e.chunk_id, e.embedding, e.vector_row
        FROM maritime_rag.chunk_embeddings e
        JOIN maritime_rag.chunks c ON c.chunk_id=e.chunk_id
        JOIN maritime_rag.documents d ON d.document_id=c.document_id
        WHERE {where}'''
    if mode == 'exact':
        nearest = f'''WITH eligible AS MATERIALIZED ({filtered}),
            nearest AS (SELECT chunk_id, vector_row,
                embedding <#> %(vector)s::vector AS distance
                FROM eligible ORDER BY distance, chunk_id LIMIT %(top_k)s)'''
    else:
        # Keep the raw distance operator in ORDER BY so pgvector can use HNSW.
        nearest = f'''WITH nearest AS MATERIALIZED (
            SELECT e.chunk_id, e.vector_row,
                e.embedding <#> %(vector)s::vector AS distance
            FROM maritime_rag.chunk_embeddings e
            JOIN maritime_rag.chunks c ON c.chunk_id=e.chunk_id
            JOIN maritime_rag.documents d ON d.document_id=c.document_id
            WHERE {where}
            ORDER BY e.embedding <#> %(vector)s::vector LIMIT %(top_k)s)'''
    cursor.execute(nearest + '''
        SELECT c.chunk_id, c.document_id, c.chunk_index, c.content_type,
            c.text, c.embedding_text, c.section, c.subsection, c.section_path,
            c.page_start, c.page_end, c.pages, c.image_paths, c.image_files,
            c.table_ids, c.table_headers, c.table_row_start, c.table_row_end,
            c.block_refs, c.metadata AS chunk_metadata, c.formula_group,
            c.split_reason, d.title, d.author, d.source_file, d.source_pdf,
            d.source_json, d.markdown_path, n.vector_row, -n.distance AS score
        FROM nearest n JOIN maritime_rag.chunks c ON c.chunk_id=n.chunk_id
        JOIN maritime_rag.documents d ON d.document_id=c.document_id
        ORDER BY n.distance, c.chunk_id''', params)
    return cursor.fetchall()


class SearchEngine:
    """Reuse one local query encoder; pin each search to a read-only DB snapshot.

    A changed current model replaces the encoder on the next query. Instances
    are intended for sequential use, not concurrent calls across threads.
    """

    def __init__(self, config: DatabaseConfig | None = None, *,
                 model_path: str | Path | None = None, device: str | None = None):
        self.config = config or DatabaseConfig.load()
        self.model_path = model_path
        self.device = device
        self._encoder = None
        self._model_id = None
        self._encoding_config = None
        self._closed = False

    def search(self, query: str, *, top_k: int = 5, content_type: str | None = None,
               document_id: str | None = None, source_file: str | None = None,
               min_score: float | None = None, mode: str = 'exact') -> dict:
        if self._closed:
            raise RuntimeError('检索器已经关闭')
        _validate_query(query, top_k, content_type, document_id, source_file, min_score, mode)
        started = perf_counter()
        with self.config.connect() as connection:
            with connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
                cursor.execute("SELECT n.nspname AS name, e.extversion FROM pg_extension e JOIN pg_namespace n ON n.oid=e.extnamespace WHERE e.extname='vector'")
                extension = cursor.fetchone()
                if extension is None:
                    raise RuntimeError('数据库缺少 pgvector，请先运行 python src/run.py database --init')
                cursor.execute(sql.SQL('SET LOCAL search_path TO maritime_rag, {}, pg_catalog').format(sql.Identifier(extension['name'])))
                cursor.execute('''SELECT r.run_id, r.model_id, r.expected_rows, r.manifest,
                    r.chunks_sha256, r.vectors_sha256, m.model_identity,
                    m.dimension, m.normalized, m.metric, m.embedding_version
                    FROM maritime_rag.embedding_runs r
                    JOIN maritime_rag.embedding_models m ON m.model_id=r.model_id
                    WHERE r.is_current AND r.status='ready' AND r.completed_at IS NOT NULL''')
                run = cursor.fetchone()
                if run is None:
                    raise RuntimeError('没有可检索的当前 ready 批次，请先运行 python src/run.py import')
                manifest = _validate_run(run)
                if (self._model_id != run['model_id'] or self._encoding_config != manifest['config']):
                    self._release_encoder()
                    overrides = {}
                    if self.model_path is not None:
                        overrides['model_path'] = self.model_path
                    if self.device is not None:
                        overrides['device'] = self.device
                    self._encoder = QueryEncoder(manifest=manifest, **overrides)
                    self._model_id = run['model_id']
                    self._encoding_config = dict(manifest['config'])
                vector = _vector_literal(self._encoder.encode(query))
                if mode == 'hnsw':
                    cursor.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(max(100, top_k)),))
                    version = tuple(int(x) for x in extension['extversion'].split('.')[:3])
                    if version >= (0, 8, 0):
                        cursor.execute("SET LOCAL hnsw.iterative_scan = 'strict_order'")
                options = dict(content_type=content_type, document_id=document_id, source_file=source_file)
                results = _nearest(cursor, run, vector, top_k, mode=mode, **options)
                actual_mode = mode
                if mode == 'hnsw' and len(results) < top_k:
                    results = _nearest(cursor, run, vector, top_k, mode='exact', **options)
                    actual_mode = 'exact_fallback'
                if min_score is not None:
                    results = [row for row in results if row['score'] >= min_score]
        for rank, row in enumerate(results, 1):
            row['rank'] = rank
            if row['chunk_metadata'].get('source_url'):
                row['source_url'] = row['chunk_metadata']['source_url']
                row['pages'] = []  # Internal synthetic page 1 is not a real PDF page.
            for field in ('source_pdf', 'source_json', 'markdown_path'):
                resolved = resolve_source(row.get(field))
                row[field] = str(resolved) if resolved else None
            row['image_files'] = [str(resolve_source(path)) for path in row['image_files']]
        return {'query': query, 'run_id': run['run_id'], 'model_id': run['model_id'],
                'mode': actual_mode, 'top_k': top_k, 'min_score': min_score,
                'filters': options, 'elapsed_seconds': round(perf_counter()-started, 3),
                'results': results}

    def _release_encoder(self) -> None:
        if self._encoder is not None:
            self._encoder.close()
        self._encoder = self._model_id = self._encoding_config = None

    def close(self) -> None:
        self._release_encoder()
        self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError('检索器已经关闭')
        return self

    def __exit__(self, *_):
        self.close()


def search(query: str, *, config: DatabaseConfig | None = None,
           model_path: str | Path | None = None, device: str | None = None, **options) -> dict:
    """One-shot search. Reuse SearchEngine for multiple queries to retain BGE."""
    with SearchEngine(config, model_path=model_path, device=device) as engine:
        return engine.search(query, **options)


def _print_response(response: dict, *, as_json: bool, full_text: bool) -> None:
    if as_json:
        print(json.dumps(response, ensure_ascii=False, indent=2, allow_nan=False))
        return
    print(f"\n批次：{response['run_id']} | 模式：{response['mode']} | "
          f"结果：{len(response['results'])} | 耗时：{response['elapsed_seconds']}s")
    if not response['results']:
        print('没有满足筛选条件或分数阈值的结果。')
    for row in response['results']:
        print(f"\n[{row['rank']}] score={row['score']:.4f} | {row['content_type']} | {row['source_file']}")
        print(f"标题：{row['title']}\n章节：{' > '.join(row['section_path']) or '未标注'}")
        if row.get('source_url'):
            print('网页：' + row['source_url'])
        else:
            print(f"页码：{', '.join(map(str, row['pages'])) or str(row['page_start'])} | chunk_id：{row['chunk_id']}")
        text = row['text']
        print(text if full_text or len(text) <= 800 else text[:800] + '…（--full-text 查看全文）')
        if row['source_pdf']:
            print(f"PDF：{row['source_pdf']}")
        if row['image_files']:
            print('图片：' + '\n'.join(row['image_files']))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('query', nargs='?', help='查询文本；省略时进入交互查询')
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--content-type', choices=CONTENT_TYPES)
    parser.add_argument('--document-id')
    parser.add_argument('--source-file', help='精确匹配 PDF 文件名')
    parser.add_argument('--min-score', type=float, help='归一化内积分数阈值，范围 -1 到 1')
    parser.add_argument('--mode', choices=('exact', 'hnsw'), default='exact')
    parser.add_argument('--env-file', type=Path, default=PROJECT_ROOT / '.env')
    parser.add_argument('--model-path', type=Path, help='搬迁后的本地模型目录，按文件内容验证新版批次')
    parser.add_argument('--device', help='查询推理设备：cpu、cuda 或 cuda:0')
    parser.add_argument('--json', action='store_true', help='输出完整 JSON；交互时每次输出一个 JSON 对象')
    parser.add_argument('--full-text', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    options = dict(top_k=args.top_k, content_type=args.content_type,
                   document_id=args.document_id, source_file=args.source_file,
                   min_score=args.min_score, mode=args.mode)
    try:
        _validate_query(args.query if args.query is not None else 'interactive', **options)
        with SearchEngine(DatabaseConfig.load(args.env_file), model_path=args.model_path,
                          device=args.device) as engine:
            if args.query is not None:
                _print_response(engine.search(args.query, **options), as_json=args.json, full_text=args.full_text)
            else:
                while True:
                    try:
                        query = input('查询（输入 /quit 退出）：')
                    except EOFError:
                        break
                    if query.strip().lower() in ('/quit', '/exit'):
                        break
                    if not query.strip():
                        continue
                    try:
                        _print_response(engine.search(query, **options), as_json=args.json, full_text=args.full_text)
                    except ValueError as exc:
                        logger.error('%s', exc)
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as exc:
        # Driver errors can include connection information; do not echo them.
        if isinstance(exc, (ValueError, RuntimeError, OSError)):
            logger.error('检索失败：%s', exc)
        else:
            logger.error('检索失败：%s；请检查数据库连接、表结构和本地模型。', type(exc).__name__)
        raise SystemExit(1) from exc


if __name__ == '__main__':
    main()
