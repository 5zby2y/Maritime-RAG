"""Publish only already computed cached vectors; never run model inference.

python src/run.py export-cache
python src/run.py import --embedding-dir data/embeddings_partial
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime


import argparse
from contextlib import closing
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import sqlite3
import tempfile
import shutil
import uuid

import numpy as np
from filelock import FileLock

from embeddings import (PROJECT_ROOT, EmbeddingConfig, EMBEDDING_VERSION,
    resolve_model, model_identity, runtime_environment, read_chunks,
    _text_hash, _hash_file, _atomic_json, VectorCache)


def export_cached_vectors(input_jsonl=PROJECT_ROOT/'data/chunks/chunks.jsonl',
                          cache_path=PROJECT_ROOT/'data/embeddings/cache.sqlite3',
                          output_dir=PROJECT_ROOT/'data/embeddings_partial', *, config=None):
    config=config or EmbeddingConfig(local_files_only=True)
    config.local_files_only=True
    config.validate()
    source=Path(input_jsonl).resolve(); cache_path=Path(cache_path).resolve()
    root=Path(output_dir).resolve()
    if not source.is_file() or not cache_path.is_file():
        raise ValueError('切块文件或向量缓存不存在')
    resolved=resolve_model(config)
    identity=model_identity(resolved,config)
    namespace=hashlib.sha256(json.dumps(identity,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    root.mkdir(parents=True,exist_ok=True)
    with FileLock(str(root/'.build.lock'),timeout=0):
        staging=Path(tempfile.mkdtemp(prefix='.building-',dir=root))
        try:
            selected=[]; vectors=[]; seen=set(); total=invalid=0
            # One read-only SQLite snapshot even if the original writer is active.
            with closing(sqlite3.connect(cache_path.as_uri()+'?mode=ro',uri=True,timeout=30)) as connection:
                connection.execute('BEGIN')
                available=connection.execute('SELECT count(*) FROM vectors WHERE namespace=?',(namespace,)).fetchone()[0]
                if not available:
                    raise ValueError('缓存中没有与当前本地模型内容身份匹配的向量；未导出或混用其他模型')
                decoder=object.__new__(VectorCache); decoder.dimension=config.dimension
                for row in read_chunks(source):
                    total+=1
                    if row['chunk_id'] in seen: raise ValueError('重复 chunk_id')
                    seen.add(row['chunk_id'])
                    cached=connection.execute('SELECT dim,data FROM vectors WHERE namespace=? AND text_hash=?',
                        (namespace,_text_hash(row['embedding_text']))).fetchone()
                    if cached is None: continue
                    vector=decoder._decode(*cached)
                    if vector is None:
                        invalid+=1; continue
                    row['source_vector_row']=row.get('vector_row',total-1)
                    row['vector_row']=len(selected)
                    selected.append(row); vectors.append(vector)
            if not selected: raise ValueError('当前切块没有可用缓存向量，未发布')
            chunks=staging/'chunks.jsonl'
            with chunks.open('w',encoding='utf-8') as stream:
                for row in selected: stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            np.save(staging/'vectors.npy',np.asarray(vectors,dtype=np.float32),allow_pickle=False)
            manifest={'embedding_version':EMBEDDING_VERSION,'created_at':datetime.now(timezone.utc).isoformat(),
                'model':config.model_name,'resolved_model':str(resolved),'model_identity':identity,
                'cache_namespace':namespace,'config':asdict(config),
                'runtime_environment':runtime_environment(resolved,config),
                'rows':len(selected),'dimension':config.dimension,'dtype':'float32',
                'normalized':True,'metric':'inner_product','cache_hits':len(selected),'new_vectors':0,
                'input_jsonl':str(source),'input_sha256':_hash_file(source),
                'chunks_sha256':_hash_file(chunks),'vectors_sha256':_hash_file(staging/'vectors.npy'),
                'partial':len(selected)<total,'source_rows':total,'missing_rows':total-len(selected),
                'invalid_cached_rows':invalid,'documents':dict(Counter(row['source_file'] for row in selected))}
            _atomic_json(staging/'manifest.json',manifest)
            runs=root/'runs'; runs.mkdir(exist_ok=True)
            final=runs/('run_partial_'+uuid.uuid4().hex[:16])
            staging.replace(final)
            _atomic_json(root/'current.json',{'run':final.relative_to(root).as_posix(),
                'manifest':'manifest.json','rows':len(selected),'dimension':config.dimension})
            return {**manifest,'output_run':str(final)}
        finally:
            if staging.exists(): shutil.rmtree(staging)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=PROJECT_ROOT/'data/chunks/chunks.jsonl')
    parser.add_argument('--cache',type=Path,default=PROJECT_ROOT/'data/embeddings/cache.sqlite3')
    parser.add_argument('--output-dir',type=Path,default=PROJECT_ROOT/'data/embeddings_partial')
    parser.add_argument('--model',default='BAAI/bge-m3')
    args=parser.parse_args()
    result=export_cached_vectors(args.input,args.cache,args.output_dir,
                                config=EmbeddingConfig(model_name=args.model,local_files_only=True))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
