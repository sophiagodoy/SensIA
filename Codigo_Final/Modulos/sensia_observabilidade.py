"""Telemetria agregada do SensIA. Não envia textos, vídeos ou sessões ao MLflow."""
import contextvars
import functools
import hashlib
import inspect
import json
import math
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag

CONTEXTO = contextvars.ContextVar('sensia_observabilidade', default=None)
_ATUAL = contextvars.ContextVar('sensia_registro_atual', default=None)

def _numero(v):
    if isinstance(v, bool): return None
    try:
        v = float(v)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError): return None

def _codigo(v):
    # Só códigos de operação/status, nunca mensagens livres de erro ou perguntas.
    return re.sub(r'[^a-zA-Z0-9_.:-]', '_', str(v))[:150]

class Observador:
    def __init__(self, uri, artefatos, pasta_local, versao='sensia_observabilidade_v1'):
        self.uri, self.versao = uri, versao
        self.client = MlflowClient(tracking_uri=uri)
        self.lock = threading.RLock()
        self.pasta = Path(pasta_local); self.pasta.mkdir(parents=True, exist_ok=True)
        self.falhas = 0
        self.parametros_versao = {}
        nome = 'SensIA - Sistema integrado'
        exp = self.client.get_experiment_by_name(nome)
        self.experimento_id = exp.experiment_id if exp else self.client.create_experiment(
            nome, artifact_location=Path(artefatos).resolve().as_uri())

    def seguro(self, funcao, *args, **kwargs):
        try:
            with self.lock: return funcao(*args, **kwargs)
        except Exception as erro:
            # Fail-open: a observabilidade não substitui o resultado/erro do produto.
            with self.lock:
                self.falhas += 1
                try:
                    with (self.pasta / 'falhas_tracking.jsonl').open('a', encoding='utf-8') as f:
                        f.write(json.dumps({'instante_ms': int(time.time()*1000),
                            'tipo': type(erro).__name__})+'\n')
                except OSError: pass
            return None

    @contextmanager
    def medir(self, componente, operacao, metricas=None, parametros=None, tags=None):
        anterior = CONTEXTO.get()
        trace = anterior['trace_id'] if anterior else uuid.uuid4().hex
        pais = {'mlflow.parentRunId': anterior['run_id']} if anterior and anterior.get('run_id') else {}
        run_tags = {'mlflow.runName': componente+':'+operacao, 'componente': componente,
                    'operacao': operacao, 'trace_id': trace, 'versao_observabilidade': self.versao, **pais}
        run = self.seguro(self.client.create_run, self.experimento_id, tags=run_tags)
        run_id = run.info.run_id if run else None
        contexto = {'trace_id':trace, 'run_id':run_id}
        token = CONTEXTO.set(contexto)
        registro = {'metricas':dict(metricas or {}), 'parametros':dict(self.parametros_versao),
                    'tags':dict(tags or {}), 'run_id':run_id, 'trace_id':trace}
        registro['parametros'].update(parametros or {})
        tok_reg = _ATUAL.set(registro)
        inicio = time.perf_counter(); status = 'FINISHED'
        try:
            yield registro
        except BaseException as erro:
            status = 'FAILED'; registro['tags']['tipo_erro'] = type(erro).__name__
            raise
        finally:
            registro['metricas']['duracao_s'] = time.perf_counter()-inicio
            registro['tags'].setdefault('resultado', 'sucesso' if status=='FINISHED' else 'falha')
            if registro['metricas'].get('falha_http', 0): status = 'FAILED'
            if run_id:
                agora = int(time.time()*1000)
                metrics = [Metric(_codigo(k), n, agora, 0) for k,v in registro['metricas'].items()
                           if (n:=_numero(v)) is not None]
                params = [Param(_codigo(k), str(v)[:500]) for k,v in registro['parametros'].items()]
                rtags = [RunTag(_codigo(k), _codigo(v)) for k,v in registro['tags'].items()]
                self.seguro(self.client.log_batch, run_id, metrics=metrics, params=params, tags=rtags)
                self.seguro(self.client.set_terminated, run_id, status=status)
            _ATUAL.reset(tok_reg); CONTEXTO.reset(token)

    def uso_llm(self, bruto):
        atual = _ATUAL.get()
        if atual is None: return
        for chave, nome, divisor in [('prompt_eval_count','tokens_entrada',1),
                ('eval_count','tokens_saida',1),('total_duration','ollama_total_s',1e9),
                ('load_duration','ollama_carga_s',1e9)]:
            n = _numero(bruto.get(chave))
            if n is not None: atual['metricas'][nome] = n/divisor

    def resumo(self, tipo, resultado, args, kwargs):
        atual = _ATUAL.get()
        if atual is None: return
        m, tags = atual['metricas'], atual['tags']
        if tipo=='recomendacao' and isinstance(resultado,dict):
            itens=resultado.get('recomendacoes',[])
            m['quantidade_recomendacoes']=len(itens)
            m['sem_alternativas']=int(not itens)
            m['outras_macroclasses']=int(bool(resultado.get('fallback_outras_macroclasses')))
            tags['estrategia']=resultado.get('estrategia','desconhecida')
            m['maximo_reducoes']=resultado.get('maximo_caracteristicas_reduzidas',0) or 0
            analise=kwargs.get('analise') or next((a for a in args if isinstance(a,dict) and 'metricas' in a),{})
            original=_numero((analise.get('metricas') or {}).get('cortes_por_minuto'))
            comparados=violacoes=0
            if original is not None:
                for item in itens:
                    cortes=_numero(item.get('cortes_por_minuto',(item.get('metricas') or {}).get('cortes_por_minuto')))
                    if cortes is not None:
                        comparados+=1;violacoes+=int(cortes>=original)
            m['alternativas_com_cortes_verificados']=comparados
            m['violacoes_regra_menos_cortes']=violacoes
        elif tipo=='conversa' and isinstance(resultado,dict):
            m['fontes_retornadas']=len(resultado.get('fontes') or [])
            m['evidencias_retornadas']=len(resultado.get('evidencias') or [])
            m['afirmacoes_descartadas']=len(resultado.get('descartadas') or [])
            estado=resultado.get('status','desconhecido')
            tags['status_funcional']=estado; tags['acao']=resultado.get('acao','desconhecida')
            m['abstencao_declarada']=int(any(k in str(estado).lower() for k in ['insuficiente','sem_evidencia','sem_fontes']))
            m['revisao_humana_sinalizada']=int('revisao_humana' in str(estado))
        elif tipo=='rag':
            fontes=resultado if isinstance(resultado,list) else []
            m['trechos_retornados']=len(fontes)
            m['documentos_distintos']=len({str(f.get('arquivo','')) for f in fontes})
            # Contagens agregadas. Não envia o texto ou metadados bibliográficos completos.
            m['trechos_pt']=sum(f.get('idioma')=='pt' for f in fontes)
            m['trechos_en']=sum(f.get('idioma')=='en' for f in fontes)
        elif tipo=='mlp' and isinstance(resultado,dict):
            m['confianca_top1']=resultado.get('confianca')
            tags['classe_prevista']=resultado.get('macroclasse','desconhecida')
        elif tipo=='processamento' and isinstance(resultado,dict):
            tags['status_funcional']=resultado.get('status','desconhecido')
            m['alertas']=len(resultado.get('alertas') or [])
            for k,v in resultado.get('tempos_s',{}).items(): m['etapa_'+_codigo(k)+'_s']=v
            tags['sem_classificacao']=str(resultado.get('classificacao') is None)

    def envolver(self, funcao, componente, operacao, tipo=None):
        original=getattr(funcao,'_sensia_obs_original',funcao)
        # Desembrulha também o monitor anterior da MLP para não registrar duas vezes.
        original=getattr(original,'_sensia_mlp_original',original)
        @functools.wraps(original)
        def monitorada(*args,**kwargs):
            with self.medir(componente,operacao) as registro:
                resultado=original(*args,**kwargs)
                try: self.resumo(tipo,resultado,args,kwargs)
                except Exception as erro: registro['tags']['resumo_indisponivel']=type(erro).__name__
                return resultado
        monitorada._sensia_obs_original=original
        return monitorada

    def envolver_metodo(self, classe, metodo, componente, operacao, tipo=None):
        setattr(classe,metodo,self.envolver(getattr(classe,metodo),componente,operacao,tipo))

class MonitorHTTP:
    """ASGI puro: não lê corpo, perguntas, vídeo ou respostas para registrar telemetria."""
    def __init__(self,app,obs,componente): self.app,self.obs,self.componente=app,obs,componente
    async def __call__(self,scope,receive,send):
        if scope['type']!='http': return await self.app(scope,receive,send)
        caminho=scope.get('path','')
        # Polling e HTML não geram milhares de runs; a tarefa inteira tem seu próprio run.
        if caminho=='/' or caminho.startswith('/api/tarefas/'):
            return await self.app(scope,receive,send)
        headers=dict(scope.get('headers',[]))
        trace=headers.get(b'x-sensia-trace-id',b'').decode('ascii',errors='ignore')
        parent=headers.get(b'x-sensia-parent-run',b'').decode('ascii',errors='ignore')
        token=None
        if re.fullmatch(r'[0-9a-f]{32}',trace):
            token=CONTEXTO.set({'trace_id':trace,'run_id':parent if re.fullmatch(r'[0-9a-f]{32}',parent) else None})
        rota=re.sub(r'/sessoes/[^/]+','/sessoes/{id}',caminho)
        if rota not in {'/health','/recomendar','/conversar','/sessoes/{id}/reset',
                         '/api/health','/api/analisar','/api/conversar'}:
            rota='/rota_nao_mapeada'
        codigo=500
        try:
            with self.obs.medir(self.componente,scope['method']+' '+rota) as registro:
                async def enviar(mensagem):
                    nonlocal codigo
                    if mensagem['type']=='http.response.start':
                        codigo=mensagem['status']
                        mensagem={**mensagem,'headers':list(mensagem.get('headers',[]))+[
                            (b'x-sensia-trace-id',registro['trace_id'].encode()),
                            (b'x-sensia-run-id',(registro['run_id'] or '').encode())]}
                    await send(mensagem)
                try: await self.app(scope,receive,enviar)
                finally:
                    registro['metricas']['http_status']=codigo
                    registro['metricas']['falha_http']=int(codigo>=400)
                    registro['tags']['resultado']='http_erro' if codigo>=400 else 'sucesso'
        finally:
            if token is not None: CONTEXTO.reset(token)

def instalar_http(app,obs,componente):
    if not getattr(app.state,'_sensia_obs',False):
        app.add_middleware(MonitorHTTP,obs=obs,componente=componente)
        app.state._sensia_obs=True
    return app

def post_com_contexto(transporte,url,dados,timeout):
    kwargs={'json':dados,'timeout':timeout}
    atual=CONTEXTO.get()
    # Compatível com transportes de teste que não recebem headers.
    try:
        parametros=inspect.signature(transporte.post).parameters
        aceita='headers' in parametros or any(p.kind==inspect.Parameter.VAR_KEYWORD for p in parametros.values())
    except (TypeError,ValueError): aceita=False
    if atual and aceita:
        kwargs['headers']={'X-SensIA-Trace-Id':atual['trace_id']}
        if atual.get('run_id'): kwargs['headers']['X-SensIA-Parent-Run']=atual['run_id']
    return transporte.post(url,**kwargs)

def snapshot_ambiente():
    from importlib.metadata import version, PackageNotFoundError
    import platform
    pacotes={}
    for nome in ['mlflow','tensorflow','torch','chromadb','fastapi','langgraph','sentence-transformers','openai-whisper']:
        try: pacotes[nome]=version(nome)
        except PackageNotFoundError: pacotes[nome]='nao_instalado'
    return {'python':platform.python_version(),'sistema':platform.system(),'pacotes':pacotes,
            'cpu_logicas':os.cpu_count()}
