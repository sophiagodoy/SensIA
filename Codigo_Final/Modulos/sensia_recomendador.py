"""Recomendação por menos cortes e maior número de reduções complementares.
Regra de seleção do protótipo, sem índice global de agitação ou interpretação clínica.
"""
from __future__ import annotations
import math
from typing import Any, Callable, Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

COMPLEMENTOS = ('saturacao_media', 'brilho_medio', 'colorido_medio')
NOMES = {'cortes_por_minuto': 'cortes estimados por minuto',
         'saturacao_media': 'saturação média', 'brilho_medio': 'valor médio da imagem (V do HSV)',
         'colorido_medio': 'descritor de colorido',
         'diferenca_media_pixels': 'variação média entre quadros'}

class ErroConsultaCatalogo(RuntimeError): pass

class Preferencias(BaseModel):
    quantidade: int = Field(default=3, ge=1, le=20)
    publico: Literal['infantil', 'adulto', 'geral'] | None = None
    permitir_outras_macroclasses: bool = True
    # Aceita clientes antigos. Este parâmetro não participa mais da decisão.
    margem_mais_calmo: float | None = Field(default=None, ge=0, le=1)

class AnaliseEntrada(BaseModel):
    video_id: str | None = None
    descricao: str = Field(min_length=1)
    classificacao: dict[str, Any] | None = None
    perfil: dict[str, Any] = Field(default_factory=dict)
    metricas: dict[str, Any]

class PedidoRecomendacao(BaseModel):
    analise: AnaliseEntrada
    preferencias: Preferencias = Field(default_factory=Preferencias)

def numero(v): return f'{float(v):.2f}'.rstrip('0').rstrip('.').replace('.', ',')

def medida(dados, campo):
    v = dados.get(campo)
    if v is None or isinstance(v, bool): return None
    try: v = float(v)
    except (TypeError, ValueError): return None
    if not math.isfinite(v) or v < 0: return None
    if campo in ('saturacao_media', 'brilho_medio') and v > 255: return None
    return v

def comparar(campo, atual, original):
    delta = atual - original
    relacao = 'menor' if delta < 0 else 'maior' if delta > 0 else 'igual'
    if campo == 'cortes_por_minuto':
        reducao = 100 * (original - atual) / original if original > 0 else None
        texto = f'Menos mudanças de plano: {numero(atual)} cortes estimados por minuto, contra {numero(original)} no seu vídeo'
        if reducao is not None: texto += f' (redução de {numero(reducao)}%)'
        texto += '.'
    elif campo == 'saturacao_media':
        descricao = 'menos saturadas' if delta < 0 else 'mais saturadas' if delta > 0 else 'com a mesma saturação média'
        texto = f'A saturação média é {relacao} (cores {descricao} em média): {numero(atual)} contra {numero(original)}.'
    elif campo == 'brilho_medio':
        descricao = 'menor' if delta < 0 else 'maior' if delta > 0 else 'igual'
        texto = f'A medida relacionada à claridade da imagem (V do HSV) é {descricao}: {numero(atual)} contra {numero(original)}.'
    else:
        texto = f'O descritor de colorido é {relacao}: {numero(atual)} contra {numero(original)}.'
    return {'campo': campo, 'nome': NOMES[campo], 'original': original, 'alternativa': atual,
            'relacao': relacao, 'reducao_percentual': (100 * (original-atual) / original) if original else None,
            'texto': texto}

class AgenteRecomendador:
    def __init__(self, colecao, gerar_embedding: Callable, pesos=None, nomes_metricas=None):
        # Assinatura mantida para compatibilidade. Não usa pesos nem score de agitação.
        self.colecao, self.gerar_embedding = colecao, gerar_embedding
        self.nomes_metricas = nomes_metricas or NOMES

    def _buscar(self, vetor, publico, macroclasse, cortes_original):
        condicoes = [{'cortes_por_minuto': {'$lt': cortes_original}}]
        if publico: condicoes.append({'publico_catalogo': publico})
        if macroclasse: condicoes.append({'macroclasse': macroclasse})
        filtro = condicoes[0] if len(condicoes)==1 else {'$and': condicoes}
        try:
            total = int(self.colecao.count())
            if total == 0: return []
            r = self.colecao.query(query_embeddings=[list(map(float, vetor))], n_results=total,
                                  where=filtro, include=['metadatas','distances'])
            metas, dist = (r.get('metadatas') or [[]])[0], (r.get('distances') or [[]])[0]
            saida = []
            for meta, distancia in zip(metas, dist):
                if not meta or not math.isfinite(float(distancia)): continue
                saida.append({**meta, 'similaridade_conteudo': max(-1., min(1., 1.-float(distancia)))})
            return saida
        except Exception as erro:
            raise ErroConsultaCatalogo(f'Falha ao consultar o ChromaDB: {erro}') from erro

    def recomendar(self, analise, preferencias=None):
        pref = Preferencias.model_validate(preferencias or {})
        dados = AnaliseEntrada.model_validate(analise)
        cortes = medida(dados.metricas, 'cortes_por_minuto')
        if cortes is None: raise ValueError('Informe cortes_por_minuto finito e não negativo.')
        classe = (dados.classificacao or {}).get('macroclasse')
        if classe is not None and not isinstance(classe, str): raise ValueError('Macroclasse inválida.')
        aviso = ('Cortes descrevem o ritmo de edição. Valores menores de saturação, V ou colorido '
                 'são preferências de comparação, sem comprovar benefício à saúde. V não mede o brilho físico da tela.')
        base = {'macroclasse_do_video': classe, 'cortes_por_minuto_do_video': cortes,
                'complementos_considerados': list(COMPLEMENTOS), 'aviso': aviso}
        def vazia():
            return {**base, 'status':'sem_alternativas', 'estrategia':'sem_alternativas',
                    'criterio':'Não há alternativa elegível com menos cortes estimados por minuto.',
                    'recomendacoes':[], 'maximo_caracteristicas_reduzidas':0,
                    'fallback_outras_macroclasses':False}
        if cortes == 0: return vazia()
        vetor = self.gerar_embedding([dados.descricao])[0]
        def elegiveis(macroclasse):
            itens = self._buscar(vetor, pref.publico, macroclasse, cortes)
            vistos, validos = set(), []
            for item in itens:
                identidade = str(item.get('video_id',''))
                if not identidade or identidade in vistos: continue
                if dados.video_id is not None and identidade == str(dados.video_id): continue
                c = medida(item, 'cortes_por_minuto')
                if c is None or c >= cortes: continue
                # Confere novamente o filtro na fronteira do serviço.
                if pref.publico and item.get('publico_catalogo') != pref.publico: continue
                if macroclasse and item.get('macroclasse') != macroclasse: continue
                vistos.add(identidade); validos.append(item)
            return validos
        itens = elegiveis(classe) if classe else elegiveis(None)
        outra_classe = False
        if not itens and classe and pref.permitir_outras_macroclasses:
            itens = elegiveis(None); outra_classe = bool(itens)
        if not itens: return vazia()
        preparados = []
        for item in itens:
            comparacoes, ausentes = [], []
            for campo in ('cortes_por_minuto',)+COMPLEMENTOS:
                original, valor = medida(dados.metricas,campo), medida(item,campo)
                if original is None or valor is None: ausentes.append(campo); continue
                comparacoes.append(comparar(campo,valor,original))
            reduzidas = [c['campo'] for c in comparacoes if c['relacao']=='menor']
            aumentadas = [c['campo'] for c in comparacoes if c['relacao']=='maior']
            preparados.append({'video_id':str(item['video_id']), 'titulo':str(item['titulo']),
                'url':str(item.get('url','')), 'macroclasse':str(item['macroclasse']),
                'publico_catalogo':str(item.get('publico_catalogo','')),
                'similaridade_conteudo':round(item['similaridade_conteudo'],3),
                'metricas':{c['campo']:c['alternativa'] for c in comparacoes},
                'comparacoes':[c['texto'] for c in comparacoes], 'detalhes_comparacao':comparacoes,
                'caracteristicas_reduzidas':reduzidas, 'caracteristicas_aumentadas':aumentadas,
                'caracteristicas_sem_comparacao':ausentes,
                'quantidade_caracteristicas_reduzidas':len(reduzidas)})
        maximo = max(i['quantidade_caracteristicas_reduzidas'] for i in preparados)
        multiplas = maximo > 1
        if multiplas:
            # Não completa a lista com candidatos de menor número de reduções.
            preparados = [i for i in preparados if i['quantidade_caracteristicas_reduzidas']==maximo]
            criterio = (f'Menos cortes e o maior número de características com valores menores '
                        f'entre as alternativas elegíveis ({maximo} características).')
            preparados.sort(key=lambda i:(len(i['caracteristicas_aumentadas']),
                -i['similaridade_conteudo'],i['metricas']['cortes_por_minuto'],i['video_id']))
        else:
            criterio = ('Nenhuma alternativa reduziu as características complementares; '
                        'a seleção usa menos cortes e similaridade de conteúdo.')
            preparados.sort(key=lambda i:(i['metricas']['cortes_por_minuto'],-i['similaridade_conteudo'],i['video_id']))
        if outra_classe: criterio += ' Não havia alternativa elegível na mesma categoria; a busca incluiu outras.'
        return {**base, 'status':'ok', 'estrategia':'multiplas_reducoes' if multiplas else 'menos_cortes',
                'criterio':criterio, 'recomendacoes':preparados[:pref.quantidade],
                'maximo_caracteristicas_reduzidas':maximo,'fallback_outras_macroclasses':outra_classe}

def criar_app(recomendador):
    app = FastAPI(title='SensIA — API de recomendação', version='2.0.0')
    @app.post('/recomendar')
    def recomendar(pedido: PedidoRecomendacao):
        try: return recomendador.recomendar(pedido.analise.model_dump(),pedido.preferencias.model_dump())
        except ErroConsultaCatalogo as erro: raise HTTPException(status_code=503,detail=str(erro)) from erro
        except (ValueError,KeyError) as erro: raise HTTPException(status_code=400,detail=str(erro)) from erro
        except Exception as erro: raise HTTPException(status_code=500,detail='Erro interno na recomendação.') from erro
    return app
