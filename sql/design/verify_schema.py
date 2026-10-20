"""Validate the proposed schema with synthetic data, then roll everything back.

Run: python -B sql/design/verify_schema.py
Uses the existing DB_* settings; never publishes into the application's schema.
"""
from pathlib import Path
import hashlib
import re
import sys
import uuid

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
import runtime  # noqa: E402,F401
from database import DatabaseConfig  # noqa: E402
import psycopg  # noqa: E402


def verify():
    schema = 'rag_design_check_' + uuid.uuid4().hex[:12]
    source = Path(__file__).with_name('schema_v2.sql').read_text(encoding='utf-8')
    if not source.rstrip().endswith('COMMIT;'):
        raise ValueError('Expected one transaction-wrapped design file')
    body = re.sub(r'^BEGIN;\r?\n', '', source, count=1, flags=re.MULTILINE)
    body = body.rstrip()[:-len('COMMIT;')].replace('maritime_rag_v2', schema)
    connection = DatabaseConfig.load().connect()
    passed = []

    def execute(query, params=()):
        return connection.execute(query.replace('design.', schema + '.'), params)

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        passed.append(name)

    def rejected(name, query, params=(), sqlstate='23503'):
        try:
            with connection.transaction():
                execute(query, params)
        except psycopg.Error as error:
            if error.sqlstate != sqlstate:
                raise AssertionError(f'{name}: unexpected SQLSTATE {error.sqlstate}') from error
            passed.append(name)
        else:
            raise AssertionError(f'{name}: invalid data was accepted')

    try:
        execute("SET LOCAL lock_timeout = '3s'")
        execute("SET LOCAL statement_timeout = '30s'")
        connection.execute(body)
        check('all 21 tables created', execute(
            'SELECT count(*) FROM pg_tables WHERE schemaname=%s', (schema,)).fetchone()[0] == 21)

        doc1, doc2 = uuid.uuid4(), uuid.uuid4()
        for doc in (doc1, doc2):
            execute("INSERT INTO design.documents(document_id,canonical_title,source_type) VALUES (%s,'Example','pdf')", (doc,))
            execute("INSERT INTO design.document_aliases VALUES (%s,'COLREGs','colregs')", (doc,))
        check('ambiguous aliases are preserved', execute(
            "SELECT count(*) FROM design.document_aliases WHERE normalized_alias='colregs'").fetchone()[0] == 2)
        v1, v2, cs1, cs2, m1, m2 = 'a'*64, 'b'*64, 'c'*64, 'd'*64, '1'*64, '2'*64
        for version, doc in ((v1, doc1), (v2, doc2)):
            execute("INSERT INTO design.document_versions(version_id,document_id,source_uri,source_file,title_snapshot) VALUES (%s,%s,'data/example.pdf','example.pdf','Example')", (version, doc))
        for cs, version in ((cs1, v1), (cs2, v2)):
            execute("INSERT INTO design.chunk_sets(chunk_set_id,version_id,parser_version,chunker_version,parser_config,chunker_config,tokenizer_identity,expected_chunks) VALUES (%s,%s,'test','test','{}','{}','{}',2)", (cs, version))
        insert_chunk = """INSERT INTO design.chunks(chunk_id,chunk_set_id,version_id,chunk_index,content_type,text,embedding_text,page_start,page_end,pages,token_count)
            VALUES (%s,%s,%s,%s,'text','Look-out','shared evidence',1,1,ARRAY[1],2)"""
        execute(insert_chunk, ('c1', cs1, v1, 0))
        rejected('incomplete chunk sets cannot become ready',
            "UPDATE design.chunk_sets SET status='ready',completed_at=now() WHERE chunk_set_id=%s", (cs1,), 'P0001')
        rejected('chunk version must match its set', insert_chunk, ('wrong-version', cs1, v2, 1))
        execute(insert_chunk, ('c2', cs1, v1, 1))
        text_hash = execute("SELECT embedding_text_sha256 FROM design.chunks WHERE chunk_id='c1'").fetchone()[0]
        check('input text hash calculated by database', text_hash == hashlib.sha256(b'shared evidence').hexdigest())
        rejected('caller cannot falsify input hash',
            "INSERT INTO design.chunks(chunk_id,chunk_set_id,version_id,chunk_index,content_type,text,embedding_text,embedding_text_sha256,page_start,page_end,pages,token_count) VALUES ('bad-hash',%s,%s,0,'text','x','x',%s,1,1,ARRAY[1],1)",
            (cs2, v2, '0'*64), 'P0001')
        execute("UPDATE design.chunk_sets SET status='ready',completed_at=now() WHERE chunk_set_id=%s", (cs1,))
        rejected('ready chunk sets cannot gain members', insert_chunk, ('c3', cs1, v1, 2), 'P0001')
        rejected('ready chunk sets cannot lose members', "DELETE FROM design.chunks WHERE chunk_id='c1'", sqlstate='P0001')
        rejected('chunk text cannot change', "UPDATE design.chunks SET text='changed' WHERE chunk_id='c1'", sqlstate='P0001')
        for model in (m1, m2):
            execute("INSERT INTO design.embedding_models(model_id,model_name,embedding_version,model_identity,inference_config) VALUES (%s,'test','test','{}','{}')", (model,))
        vector = '[' + ','.join(['1'] + ['0']*1023) + ']'
        execute('INSERT INTO design.embedding_vectors(model_id,embedding_text_sha256,embedding) VALUES (%s,%s,%s)', (m1,text_hash,vector))
        rejected('zero vectors rejected', 'INSERT INTO design.embedding_vectors(model_id,embedding_text_sha256,embedding) VALUES (%s,%s,%s)',
            (m2,text_hash,'['+','.join(['0']*1024)+']'), '23514')
        rejected('vector payload cannot change', 'UPDATE design.embedding_vectors SET embedding=%s WHERE model_id=%s', (vector,m1), 'P0001')
        for run in ('r1','r2','incomplete'):
            execute("INSERT INTO design.embedding_runs(run_id,model_id,expected_rows,manifest) VALUES (%s,%s,2,'{}')", (run,m1))
        rejected('models cannot mix within a batch', 'INSERT INTO design.run_chunks VALUES (%s,%s,%s,%s,0)', ('r1',m2,'c1',text_hash))
        rejected('text hashes must match both chunk and vector', 'INSERT INTO design.run_chunks VALUES (%s,%s,%s,%s,0)', ('r1',m1,'c1','0'*64))
        for run in ('r1','r2'):
            for position, chunk in enumerate(('c1','c2')):
                execute('INSERT INTO design.run_chunks VALUES (%s,%s,%s,%s,%s)', (run,m1,chunk,text_hash,position))
            execute('SELECT design.publish_run(%s)', (run,))
        check('one vector reused by four memberships', execute('SELECT count(*) FROM design.embedding_vectors').fetchone()[0] == 1
              and execute('SELECT count(*) FROM design.run_chunks').fetchone()[0] == 4)
        check('atomic current batch switch', execute('SELECT run_id FROM design.embedding_runs WHERE is_current').fetchall() == [('r2',)])
        execute('INSERT INTO design.run_chunks VALUES (%s,%s,%s,%s,0)', ('incomplete',m1,'c1',text_hash))
        rejected('incomplete batch cannot be published', "SELECT design.publish_run('incomplete')", sqlstate='P0001')
        rejected('direct status changes cannot bypass completeness checks',
            "UPDATE design.embedding_runs SET status='ready',completed_at=now() WHERE run_id='incomplete'", sqlstate='P0001')
        check('failed publish preserves current batch', execute('SELECT run_id FROM design.embedding_runs WHERE is_current').fetchall() == [('r2',)])
        rejected('ready batch membership immutable', "DELETE FROM design.run_chunks WHERE run_id='r1'", sqlstate='P0001')
        rejected('current batch protected from deletion', "DELETE FROM design.embedding_runs WHERE run_id='r2'", sqlstate='P0001')
        rejected('ready batch manifest immutable', "UPDATE design.embedding_runs SET manifest=%s::jsonb WHERE run_id='r1'", ('{"changed":true}',), 'P0001')
        rejected('two current batches rejected', "UPDATE design.embedding_runs SET is_current=true WHERE run_id='r1'", sqlstate='23505')

        session = execute('INSERT INTO design.chat_sessions DEFAULT VALUES RETURNING session_id').fetchone()[0]
        turn = execute("INSERT INTO design.chat_turns(session_id,turn_no,request_id,question) VALUES (%s,1,'request-1','Question') RETURNING turn_id", (session,)).fetchone()[0]
        rejected('duplicate requests rejected', "INSERT INTO design.chat_turns(session_id,turn_no,request_id,question) VALUES (%s,2,'request-1','Question')", (session,), '23505')
        rejected('one active request per session', "INSERT INTO design.chat_turns(session_id,turn_no,request_id,question) VALUES (%s,2,'request-2','Question')", (session,), '23505')
        rejected('cannot delete active session', 'DELETE FROM design.chat_sessions WHERE session_id=%s', (session,), 'P0001')
        execute("UPDATE design.chat_turns SET task_state='complete',answer_text='Answer',finished_at=now() WHERE turn_id=%s", (turn,))
        call = execute("INSERT INTO design.tool_calls(turn_id,call_no,server_name,tool_name,arguments,state,finished_at) VALUES (%s,1,'local','knowledge_search','{}','complete',now()) RETURNING tool_call_id", (turn,)).fetchone()[0]
        execute("INSERT INTO design.turn_citations(turn_id,source_label,citation_no,source_kind,run_id,chunk_id,tool_call_id,quote,source_snapshot,validation_state) VALUES (%s,'S1',1,'chunk','r1','c1',%s,'shared evidence','{}','passed')", (turn,call))
        rejected('cited batch cannot be removed', "DELETE FROM design.embedding_runs WHERE run_id='r1'", sqlstate='23503')

        dataset, other_dataset = uuid.uuid4(), uuid.uuid4()
        questions = []
        for index, dataset_id in enumerate((dataset,other_dataset),1):
            execute("INSERT INTO design.evaluation_sets(dataset_id,dataset_key,version,content_sha256) VALUES (%s,'test',%s,%s)", (dataset_id,str(index),'f'*64))
            questions.append(execute("INSERT INTO design.evaluation_questions(dataset_id,external_id,question,category) VALUES (%s,'Q001','Question','test') RETURNING question_id", (dataset_id,)).fetchone()[0])
        check('same question code permitted across dataset versions', len(set(questions)) == 2)
        erun = execute("INSERT INTO design.evaluation_runs(dataset_id,run_id,config,code_version) VALUES (%s,'r1','{}','test') RETURNING evaluation_run_id", (dataset,)).fetchone()[0]
        insert_query = "INSERT INTO design.retrieval_queries(run_id,evaluation_run_id,dataset_id,question_id,query_text,requested_strategy,top_k,candidate_k,parameters) VALUES (%s,%s,%s,%s,'Question','hybrid',5,20,'{}') RETURNING query_id"
        rejected('evaluation cannot mix dataset versions', insert_query, ('r1',erun,other_dataset,questions[1]))
        rejected('evaluation cannot mix corpus snapshots', insert_query, ('r2',erun,dataset,questions[0]))
        query = execute(insert_query, ('r1',erun,dataset,questions[0])).fetchone()[0]
        execute("INSERT INTO design.retrieval_hits(query_id,run_id,rank,chunk_id) VALUES (%s,'r1',1,'c1')", (query,))
        rejected('hits must use the query corpus snapshot', "INSERT INTO design.retrieval_hits(query_id,run_id,rank,chunk_id) VALUES (%s,'r2',2,'c2')", (query,))
        rejected('rank cannot be duplicated', "INSERT INTO design.retrieval_hits(query_id,run_id,rank,chunk_id) VALUES (%s,'r1',1,'c2')", (query,), '23505')
        rejected('rank cannot exceed top-k', "INSERT INTO design.retrieval_hits(query_id,run_id,rank,chunk_id) VALUES (%s,'r1',6,'c2')", (query,), '23514')
        rejected('NaN scores rejected', "INSERT INTO design.retrieval_hits(query_id,run_id,rank,chunk_id,dense_score) VALUES (%s,'r1',2,'c2','NaN')", (query,), '23514')
        check('unjudged relevance stays null', execute('SELECT manual_relevant FROM design.retrieval_hits WHERE query_id=%s', (query,)).fetchone()[0] is None)
        zero = execute("INSERT INTO design.retrieval_queries(run_id,query_text,requested_strategy,top_k,candidate_k,parameters,state,elapsed_ms,actual_strategy,finished_at) VALUES ('r1','no evidence','lexical',5,20,'{}','complete',100,'lexical',now()) RETURNING query_id").fetchone()[0]
        check('zero-hit query retains one timing record', execute('SELECT elapsed_ms,(SELECT count(*) FROM design.retrieval_hits h WHERE h.query_id=q.query_id) FROM design.retrieval_queries q WHERE query_id=%s', (zero,)).fetchone() == (100,0))
        rejected('gold evidence must reference matching document version', 'INSERT INTO design.evaluation_evidence(question_id,evidence_no,version_id,chunk_id,page_start,page_end,quote,annotated_by) VALUES (%s,1,%s,\'c1\',1,1,\'quote\',\'test\')', (questions[0],v2))
        rejected('external assets cannot also contain database bytes', "INSERT INTO design.document_assets(version_id,asset_kind,storage_backend,storage_uri,content) VALUES (%s,'image','file','data/image.png',%s)", (v1,b'bytes'), '23514')
        execute('DELETE FROM design.chat_sessions WHERE session_id=%s', (session,))
        check('completed session deletion cascades through chat records', execute('SELECT (SELECT count(*) FROM design.chat_turns),(SELECT count(*) FROM design.tool_calls),(SELECT count(*) FROM design.turn_citations)').fetchone() == (0,0,0))
        check('session deletion preserves knowledge-base content', execute('SELECT (SELECT count(*) FROM design.documents),(SELECT count(*) FROM design.chunks),(SELECT count(*) FROM design.embedding_vectors)').fetchone() == (2,2,1))
        print(f'PASS: {len(passed)} schema and integrity checks')
    finally:
        connection.rollback()
        try:
            if not connection.execute('SELECT to_regnamespace(%s) IS NULL', (schema,)).fetchone()[0]:
                raise AssertionError('Temporary validation schema survived rollback')
            print('ROLLBACK verified: validation schema removed; no application tables changed')
        finally:
            connection.rollback()
            connection.close()


if __name__ == '__main__':
    verify()
