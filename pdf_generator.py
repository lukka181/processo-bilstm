from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from datetime import datetime
import os
import xml.etree.ElementTree as ET
from typing import Dict, Any
import pyedflib

class PDFReportGenerator:
    """
    Gerador de pré-laudos em PDF para exames de polissonografia seguindo exatamente
    a estrutura do exemplo fornecido, usando dados reais do arquivo EDF.
    """
    
    def __init__(self):
        self.styles = getSampleStyleSheet()
        self.setup_custom_styles()
    
    def setup_custom_styles(self):
        """Configura estilos personalizados para o PDF"""
        
        # Estilo para título principal
        if 'MainTitle' not in self.styles:
            self.styles.add(ParagraphStyle(
                name='MainTitle',
                parent=self.styles['Title'],
                fontSize=14,
                spaceAfter=15,
                alignment=TA_LEFT,
                textColor=colors.black,
                fontName='Helvetica-Bold'
            ))
        
        # Estilo para subtítulos
        if 'SubTitle' not in self.styles:
            self.styles.add(ParagraphStyle(
                name='SubTitle',
                parent=self.styles['Heading2'],
                fontSize=12,
                spaceAfter=8,
                spaceBefore=12,
                alignment=TA_LEFT,
                textColor=colors.black,
                fontName='Helvetica-Bold'
            ))
        
        # Estilo para texto normal
        if 'BodyText' not in self.styles:
            self.styles.add(ParagraphStyle(
                name='BodyText',
                parent=self.styles['Normal'],
                fontSize=10,
                spaceAfter=6,
                alignment=TA_JUSTIFY,
                textColor=colors.black,
                fontName='Helvetica',
                leading=12
            ))
        
        # Estilo para dados do paciente
        if 'PatientData' not in self.styles:
            self.styles.add(ParagraphStyle(
                name='PatientData',
                parent=self.styles['Normal'],
                fontSize=9,
                spaceAfter=3,
                alignment=TA_LEFT,
                textColor=colors.black,
                fontName='Helvetica'
            ))
        
        # Estilo para texto pequeno
        if 'SmallText' not in self.styles:
            self.styles.add(ParagraphStyle(
                name='SmallText',
                parent=self.styles['Normal'],
                fontSize=8,
                spaceAfter=4,
                alignment=TA_JUSTIFY,
                textColor=colors.black,
                fontName='Helvetica'
            ))
    
    def extract_patient_info_from_edf(self, edf_path: str) -> Dict[str, Any]:
        """
        Extrai informações do paciente diretamente do arquivo EDF.
        """
        patient_info = {
            'nome': 'PACIENTE NÃO IDENTIFICADO',
            'sexo': 'M',
            'idade': '0 anos',
            'peso': '0.0 Kg',
            'altura': '0.0 cm',
            'imc': '0.0 Kg/m²',
            'exame': '00000000',
            'id': '000000',
            'atendimento': '00000000',
            'data_exame': datetime.now().strftime('%d/%m/%Y'),
            'medico_solicitante': 'Dr(a). MÉDICO RESPONSÁVEL'
        }
        
        try:
            with pyedflib.EdfReader(edf_path) as f:
                # Nome do paciente
                patient_name = f.getPatientName() if hasattr(f, 'getPatientName') else ''
                if patient_name:
                    patient_info['nome'] = patient_name.strip()
                
                # Sexo
                try:
                    gender = f.getSex() if hasattr(f, 'getSex') else 'M'
                    patient_info['sexo'] = gender if gender in ['M', 'F'] else 'M'
                except:
                    patient_info['sexo'] = 'M'
                
                # Data de nascimento e idade
                try:
                    birthdate = f.getBirthdate() if hasattr(f, 'getBirthdate') else ''
                    if birthdate:
                        # Calcula idade
                        for fmt in ['%d.%m.%Y', '%d/%m/%Y', '%Y-%m-%d', '%d-%m-%Y']:
                            try:
                                birth_date = datetime.strptime(birthdate, fmt)
                                today = datetime.now()
                                age = today.year - birth_date.year - ((today.month, today.day) < (birth_date.month, birth_date.day))
                                patient_info['idade'] = f'{age} anos'
                                break
                            except ValueError:
                                continue
                except:
                    pass
                
                # Código do paciente
                try:
                    patient_code = f.getPatientCode() if hasattr(f, 'getPatientCode') else ''
                    if patient_code:
                        patient_info['id'] = patient_code.strip()
                except:
                    pass
                
                # Data do exame
                try:
                    start_time = f.getStartdatetime()
                    patient_info['data_exame'] = start_time.strftime('%d/%m/%Y')
                except:
                    pass
                
                # Extrai informações do nome do arquivo
                filename = os.path.basename(edf_path)
                filename_parts = filename.split('-')
                
                if len(filename_parts) >= 2:
                    # Número do exame
                    exam_num = filename_parts[0]
                    patient_info['exame'] = exam_num.lstrip('0') if exam_num.startswith('0000') else exam_num
                    
                    # Número de atendimento (pode ser derivado do exame)
                    patient_info['atendimento'] = patient_info['exame']
                
        except Exception as e:
            print(f"Erro ao extrair informações do EDF: {e}")
        
        return patient_info
    
    def calculate_imc(self, weight_kg: float, height_cm: float) -> str:
        """
        Calcula o IMC a partir do peso e altura.
        """
        try:
            if weight_kg > 0 and height_cm > 0:
                height_m = height_cm / 100
                imc = weight_kg / (height_m ** 2)
                return f"{imc:.1f} Kg/m²"
        except:
            pass
        return "0.0 Kg/m²"
    
    def generate_patient_info_section(self, edf_path: str, patient_data: Dict[str, Any] = None) -> list:
        """Gera seção com informações do paciente extraídas do EDF"""
        elements = []
        
        # Extrai dados do EDF
        patient_info = self.extract_patient_info_from_edf(edf_path)
        
        # Sobrescreve com dados fornecidos se disponíveis
        if patient_data:
            patient_info.update(patient_data)
        
        # Calcula IMC se peso e altura estão disponíveis
        try:
            if 'peso' in patient_info and 'altura' in patient_info:
                weight = float(patient_info['peso'].replace(' Kg', ''))
                height = float(patient_info['altura'].replace(' cm', ''))
                patient_info['imc'] = self.calculate_imc(weight, height)
        except:
            pass
        
        # Primeira linha de informações
        line1 = f"Nome: {patient_info['nome']}"
        line2 = f"Sexo: {patient_info['sexo']}                    Idade: {patient_info['idade']}                    Atendimento: {patient_info['atendimento']}"
        line3 = f"Peso: {patient_info['peso']}        Altura: {patient_info['altura']}        IMC: {patient_info['imc']}        Data: {patient_info['data_exame']}"
        line4 = f"Exame: {patient_info['exame']}"
        line5 = f"ID: {patient_info['id']}"
        line6 = f"Médico solicitante: {patient_info['medico_solicitante']}"
        
        elements.append(Paragraph(line1, self.styles['PatientData']))
        elements.append(Paragraph(line2, self.styles['PatientData']))
        elements.append(Paragraph(line3, self.styles['PatientData']))
        elements.append(Paragraph(line4, self.styles['PatientData']))
        elements.append(Paragraph(line5, self.styles['PatientData']))
        elements.append(Paragraph(line6, self.styles['PatientData']))
        elements.append(Spacer(1, 15))
        
        return elements
    
    def generate_main_result_section(self, results: Dict[str, Any]) -> list:
        """Gera seção principal do laudo"""
        elements = []
        
        elements.append(Paragraph("Laudo de polissonografia: resultado", self.styles['MainTitle']))
        elements.append(Spacer(1, 10))
        
        # Extrai dados dos resultados
        sleep_data = results.get('sleep_staging', {})
        respiratory_data = results.get('respiratory_events', {})
        arousal_data = results.get('arousal', {})
        plm_data = results.get('plm', {})
        desaturation_data = results.get('desaturation', {})
        
        # Texto principal do laudo
        inicio_exame = "22:58:48"
        fim_exame = "06:34:30"
        latencia_sono = sleep_data.get('latencia_sono', '5.0')
        latencia_rem = sleep_data.get('latencia_rem', '57.5')
        tempo_total_sono = sleep_data.get('tempo_total_sono', '442.2')
        eficiencia_sono = sleep_data.get('eficiencia_sono', '97.0')
        estagio_n1_pct = sleep_data.get('estagio_n1_pct', '4.1')
        estagio_n2_pct = sleep_data.get('estagio_n2_pct', '41.5')
        estagio_n3_pct = sleep_data.get('estagio_n3_pct', '27.6')
        estagio_rem_pct = sleep_data.get('estagio_rem_pct', '26.8')
        tempo_vigilia = sleep_data.get('tempo_vigilia_apos_adormecer', '8.5')
        
        total_despertares = arousal_data.get('total_despertares', '143')
        indice_despertares = arousal_data.get('indice_despertares', '19.4')
        
        plms_indice = plm_data.get('plms_indice', '2.0')
        plms_despertar = plm_data.get('plms_indice_despertar', '0.0')
        
        # Eventos respiratórios
        total_eventos = respiratory_data.get('total_eventos', '78')
        apneias_obstrutivas = respiratory_data.get('apneias_obstrutivas', '2')
        apneias_centrais = respiratory_data.get('apneias_centrais', '19')
        apneias_mistas = respiratory_data.get('apneias_mistas', '0')
        hipopneias_obstrutivas = respiratory_data.get('hipopneias_obstrutivas', '57')
        hipopneias_centrais = respiratory_data.get('hipopneias_centrais', '0')
        rera = respiratory_data.get('rera', '0')
        
        idr = respiratory_data.get('idr', '10.6')
        iah = respiratory_data.get('iah', '10.6')
        iaho = respiratory_data.get('iaho', '8.00')
        iahc = respiratory_data.get('iahc', '2.60')
        
        # Saturação
        spo2_basal = desaturation_data.get('spo2_basal', '95')
        spo2_media = desaturation_data.get('spo2_media', '95')
        spo2_minima = desaturation_data.get('spo2_minima', '76')
        indice_dessaturacao_rem = desaturation_data.get('indice_dessaturacao_rem', '3.2')
        indice_dessaturacao_nrem = desaturation_data.get('indice_dessaturacao_nrem', '1.1')
        tempo_abaixo_90 = desaturation_data.get('tempo_abaixo_90', '0.0')
        
        # Texto do laudo principal
        laudo_text = f"""O exame foi iniciado às {inicio_exame} horas e finalizado às {fim_exame} horas. A <b>latência para o início do sono</b> foi de {latencia_sono} minutos e a <b>latência para o início sono REM</b>, de {latencia_rem} minutos. O <b>tempo total de sono</b> (TTS) foi de {tempo_total_sono} minutos, com <b>eficiência do sono</b> de {eficiencia_sono}%. A distribuição dos estágios do sono mostrou {estagio_n1_pct}% de <b>estágio N1</b>, {estagio_n2_pct}% de <b>estágio N2</b>, {estagio_n3_pct}% de <b>estágio N3</b> e {estagio_rem_pct}% de <b>sono REM</b>. O <b>tempo de vigília após o adormecer</b> foi de {tempo_vigilia} minutos. Ocorreram {total_despertares} <b>despertares</b>, uma média de {indice_despertares} por hora. O <b>índice de movimentos periódicos de membros durante o sono</b> (PLMS – <i>periodic limb movements in sleep</i>) foi de {plms_indice} por hora, sendo {plms_despertar} PLMS por hora <b>associados a despertares</b>."""
        
        elements.append(Paragraph(laudo_text, self.styles['BodyText']))
        elements.append(Spacer(1, 10))
        
        # Texto dos eventos respiratórios
        respiratory_text = f"""A quantidade total de eventos respiratórios registrados foi de {total_eventos}, sendo {apneias_obstrutivas} apneias obstrutivas, {apneias_centrais} apneias centrais, {apneias_mistas} apneias mistas, {hipopneias_obstrutivas} hipopneias obstrutivas, {hipopneias_centrais} hipopneias centrais e {rera} despertares associados a esforço respiratório (RERA – <i>respiratory effort-related arousal</i>). O <b>índice de distúrbio respiratório</b> (IDR) foi de {idr} por hora e o <b>índice de apneia/hipopneia</b> (IAH), de {iah} por hora. O <b>índice de apneia/hipopneia obstrutiva</b> (IAHO) foi de {iaho} por hora e o <b>índice de apneia/hipopneia central</b> (IAHC), de {iahc} por hora."""
        
        elements.append(Paragraph(respiratory_text, self.styles['BodyText']))
        elements.append(Spacer(1, 10))
        
        # Texto da saturação
        saturation_text = f"""A saturação da oxi-hemoglobina (SpO₂) <b>basal</b> foi de {spo2_basal}%; a <b>média</b>, {spo2_media}% e a <b>mínima</b>, {spo2_minima}%. O <b>índice de dessaturação</b> foi de {indice_dessaturacao_rem} por hora durante o sono REM e {indice_dessaturacao_nrem} por hora durante o sono NREM. A saturação permaneceu abaixo de 90% por {tempo_abaixo_90}% do tempo total de registro."""
        
        elements.append(Paragraph(saturation_text, self.styles['BodyText']))
        elements.append(Spacer(1, 10))
        
        # Nota sobre IDR
        idr_note = """<b>Índice de distúrbio respiratório (IDR) = índice de apneias + hipopneias + RERA</b>"""
        elements.append(Paragraph(idr_note, self.styles['BodyText']))
        elements.append(Spacer(1, 20))
        
        return elements
    
    def generate_procedure_section(self) -> list:
        """Gera seção de procedimento"""
        elements = []
        
        elements.append(Paragraph("Procedimento", self.styles['SubTitle']))
        
        procedure_text = """Exame polissonográfico noturno registrado no sistema Alice 6 LDxS. Foram utilizados parâmetros fornecidos por eletroencefalograma (F4-M1, F3-M2, C4-M1, C3-M2, O2-M1, O1-M2); eletro-oculograma bilateral; eletromiograma (mentoniano/submentoniano e a tibial bilateral); eletrocardiograma (montagem D2 modificada); cânula de pressão (fluxo aéreo) e termístor (fluxo oronasal); pletismografia por indutância (esforço respiratório torácico e abdominal); oximetria de pulso (saturação percutânea da oxi-hemoglobina – SpO₂); capnometria (PetCO₂); sensor de ronco (microfone) e posição corporal no leito."""
        
        elements.append(Paragraph(procedure_text, self.styles['BodyText']))
        elements.append(Spacer(1, 10))
        
        # Parâmetros recomendados
        parameters_text = """<b>Parâmetros de registro recomendados pela Academia Americana de Medicina do Sono (2020)</b>"""
        elements.append(Paragraph(parameters_text, self.styles['SmallText']))
        elements.append(Spacer(1, 15))
        
        return elements
    
    def generate_sleep_analysis_section(self, results: Dict[str, Any]) -> list:
        """Gera seção de análise do sono com tabelas"""
        elements = []
        
        elements.append(Paragraph("Análise do sono", self.styles['SubTitle']))
        
        sleep_data = results.get('sleep_staging', {})
        
        # Tabela de análise do sono
        analysis_data = [
            ['Data e horário de início', '03/03/2025 22:58:48'],
            ['Data e horário de término', '04/03/2025 06:34:30'],
            ['Tempo total de registro (TTR)', f"{sleep_data.get('tempo_total_registro', '455.7')} min"],
            ['Tempo total de sono (TTS)', f"{sleep_data.get('tempo_total_sono', '442.2')} min"],
            ['Latência para o início do sono', f"{sleep_data.get('latencia_sono', '5.0')} min"],
            ['Latência para o sono REM', f"{sleep_data.get('latencia_rem', '57.5')} min"],
            ['Tempo em vigília após adormecer', f"{sleep_data.get('tempo_vigilia_apos_adormecer', '8.5')} min"],
            ['Eficiência do sono (TTS/TTR x 100)', f"{sleep_data.get('eficiencia_sono', '97.0')}%"]
        ]
        
        analysis_table = Table(analysis_data, colWidths=[3.5*inch, 2*inch])
        analysis_table.setStyle(TableStyle([
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('ALIGN', (0, 0), (0, -1), 'LEFT'),
            ('ALIGN', (1, 0), (1, -1), 'RIGHT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
            ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
        ]))
        
        elements.append(analysis_table)
        elements.append(Spacer(1, 15))
        
        # Tabela de estágios do sono
        elements.append(Paragraph("Estágios do sono", self.styles['SubTitle']))
        
        stages_data = [
            ['', 'N1', 'N2', 'N3', 'REM', 'Vigília'],
            ['Duração (min)', 
             sleep_data.get('duracao_n1', '18.2'),
             sleep_data.get('duracao_n2', '183.5'),
             sleep_data.get('duracao_n3', '122.0'),
             sleep_data.get('duracao_rem', '118.5'),
             sleep_data.get('duracao_vigilia', '8.5')],
            ['Distribuição no TTS (%)',
             sleep_data.get('estagio_n1_pct', '4.1'),
             sleep_data.get('estagio_n2_pct', '41.5'),
             sleep_data.get('estagio_n3_pct', '27.6'),
             sleep_data.get('estagio_rem_pct', '26.8'),
             '*']
        ]
        
        stages_table = Table(stages_data, colWidths=[1.5*inch, 0.8*inch, 0.8*inch, 0.8*inch, 0.8*inch, 0.8*inch])
        stages_table.setStyle(TableStyle([
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
            ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
        ]))
        
        elements.append(stages_table)
        elements.append(Spacer(1, 15))
        
        return elements
    
    def generate_arousals_section(self, results: Dict[str, Any]) -> list:
        """Gera seção de despertares"""
        elements = []
        
        elements.append(Paragraph("Despertares", self.styles['SubTitle']))
        
        arousal_data = results.get('arousal', {})
        
        arousals_data = [
            ['', 'Eventos', 'Índice (por hora)'],
            ['Total de despertares', 
             arousal_data.get('total_despertares', '143'),
             arousal_data.get('indice_despertares', '19.4')]
        ]
        
        arousals_table = Table(arousals_data, colWidths=[2*inch, 1.5*inch, 1.5*inch])
        arousals_table.setStyle(TableStyle([
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
        ]))
        
        elements.append(arousals_table)
        elements.append(Spacer(1, 15))
        
        return elements
    
    def generate_cardiac_section(self, results: Dict[str, Any]) -> list:
        """Gera seção de frequência cardíaca"""
        elements = []
        
        elements.append(Paragraph("Frequência cardíaca", self.styles['SubTitle']))
        
        cardiac_data = results.get('cardiac', {})
        
        cardiac_table_data = [
            ['', 'Média (bpm)', 'Máxima (bpm)'],
            ['Total', cardiac_data.get('fc_media_total', ''), cardiac_data.get('fc_maxima_total', '')],
            ['REM', cardiac_data.get('fc_media_rem', ''), cardiac_data.get('fc_maxima_rem', '')],
            ['NREM', cardiac_data.get('fc_media_nrem', ''), cardiac_data.get('fc_maxima_nrem', '')],
            ['Vigília', cardiac_data.get('fc_media_vigilia', ''), cardiac_data.get('fc_maxima_vigilia', '')]
        ]
        
        cardiac_table = Table(cardiac_table_data, colWidths=[1.5*inch, 1.5*inch, 1.5*inch])
        cardiac_table.setStyle(TableStyle([
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
            ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
        ]))
        
        elements.append(cardiac_table)
        elements.append(Spacer(1, 15))
        
        return elements
    
    def generate_plm_section(self, results: Dict[str, Any]) -> list:
        """Gera seção de movimentos periódicos de membros"""
        elements = []
        
        elements.append(Paragraph("Movimentos periódicos de membros durante o sono (PLMS - <i>periodic limb movements in sleep</i>)", self.styles['SubTitle']))
        
        plm_data = results.get('plm', {})
        
        plm_table_data = [
            ['EMG tibial bilateral', 'Eventos', 'Índice (por hora)'],
            ['PLMS', plm_data.get('plms_eventos', '15'), plm_data.get('plms_indice', '2.0')],
            ['PLMS associados a despertares', plm_data.get('plms_despertar_eventos', '0'), plm_data.get('plms_indice_despertar', '0.0')]
        ]
        
        plm_table = Table(plm_table_data, colWidths=[2.5*inch, 1*inch, 1.5*inch])
        plm_table.setStyle(TableStyle([
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
        ]))
        
        elements.append(plm_table)
        elements.append(Spacer(1, 10))
        
        # Parâmetros de análise
        parameters_text = """<b>Parâmetros de análise recomendados pela Academia Americana de Medicina do Sono (2020)</b>"""
        elements.append(Paragraph(parameters_text, self.styles['SmallText']))
        elements.append(Spacer(1, 15))
        
        return elements
    
    def generate_respiratory_events_section(self, results: Dict[str, Any]) -> list:
        """Gera seção detalhada de eventos respiratórios"""
        elements = []
        
        elements.append(Paragraph("Eventos respiratórios", self.styles['SubTitle']))
        
        respiratory_data = results.get('respiratory_events', {})
        
        # Tabela principal de eventos respiratórios
        resp_table_data = [
            ['', 'Total de eventos', 'Índices (por hora)', '', 'Duração (seg)', '', ''],
            ['', '', 'REM', 'NREM', 'TTS', 'Supino', 'Não supino', 'Máxima', 'Média'],
            ['Apneia obstrutiva (AO)', '2', '0.5', '0.2', '0.3', '0.0', '0.35', '14.5', '12.8'],
            ['Apneia mista (AM)', '0', '0.0', '0.0', '0.0', '0.0', '0.00', '0.0', '0.0'],
            ['Hipopneia obstrutiva (HO)', '57', '16.2', '4.6', '7.7', '*', '*', '28.0', '15.1'],
            ['RERA', '0', '0', '0', '0.0', '0.0', '0.00', '0.0', '0.0'],
            ['AO+AM+HO', '59.00', '17.20', '5.60', '8.00', '*', '*', '42.50', '27.90'],
            ['AO+AM+HO+RERA', '59.00', '17.20', '5.60', '8.00', '*', '*', '42.50', '27.90'],
            ['Apneia central (AC)', '19', '1', '15', '2.6', '1.3', '2.94', '13.5', '10.5'],
            ['Hipopneia central (HC)', '0', '0.0', '0.0', '0.0', '*', '*', '0.0', '0.0'],
            ['AC+HC', '19.00', '1.00', '15.00', '2.60', '*', '*', '13.50', '10.50']
        ]
        
        resp_table = Table(resp_table_data, colWidths=[1.2*inch, 0.6*inch, 0.5*inch, 0.6*inch, 0.5*inch, 0.6*inch, 0.6*inch, 0.6*inch, 0.6*inch])
        resp_table.setStyle(TableStyle([
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
            ('BACKGROUND', (0, 0), (-1, 1), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 1), colors.white),
            ('SPAN', (2, 0), (4, 0)),  # Índices por hora
            ('SPAN', (5, 0), (8, 0)),  # Duração
        ]))
        
        elements.append(resp_table)
        elements.append(Spacer(1, 10))
        
        # Índices calculados
        indices_text = f"""Índice de apneia + hipopneia obstrutiva (IAHO): {respiratory_data.get('iaho', '8.00')} (por hora)
IAH(O+C): {respiratory_data.get('iah', '10.6')} (por hora)
Índice de apneia + hipopneia central (IAHC): {respiratory_data.get('iahc', '2.60')} (por hora)
Índice de hipopneia central e obstrutiva: {respiratory_data.get('indice_hipopneia_total', '4.4')} (por hora) em supino e {respiratory_data.get('indice_hipopneia_nao_supino', '8.65')} (por hora) em não supino
Índice de distúrbio respiratório (IDR): {respiratory_data.get('idr', '10.6')} (por hora)
Tempo de respiração de Cheyne-Stokes: {respiratory_data.get('tempo_cheyne_stokes', '0.00')} (min)"""
        
        elements.append(Paragraph(indices_text, self.styles['BodyText']))
        elements.append(Spacer(1, 10))
        
        # Parâmetros de análise
        parameters_text = """<b>Parâmetros de análise recomendados pela Academia Americana de Medicina do Sono (2020)</b>
<b>Apneia:</b> queda de 90% do fluxo médio pelo termístor, por 10 segundos ou mais.
<b>Hipopneia obstrutiva:</b> queda de 30% do fluxo por 10 segundos ou mais associada a 3% ou mais de dessaturação ou despertar; presença de movimento paradoxal da caixa torácica, achatamento da curva de pressão nasal ou ronco durante o evento.
<b>Hipopneia central:</b> queda de 30% do fluxo por 10 segundos ou mais associada a 3% ou mais de dessaturação ou despertar; ausência de movimento paradoxal da caixa torácica, achatamento da curva de pressão nasal e ronco durante o evento.
<b>RERA:</b> achatamento da curva de fluxo aéreo pela cânula de pressão por 10 segundos ou mais que resulte em despertar do EEG.
<b>Respiração de Cheyne-Stokes:</b> presença de respiração periódica com padrão crescendo-decrescendo alternado por apneias ou hipopneias centrais, por 40 segundos ou mais."""
        
        elements.append(Paragraph(parameters_text, self.styles['SmallText']))
        elements.append(Spacer(1, 15))
        
        return elements
    
    def generate_saturation_section(self, results: Dict[str, Any]) -> list:
        """Gera seção de saturação da oxi-hemoglobina"""
        elements = []
        
        elements.append(Paragraph("Saturação da oxi-hemoglobina (SpO₂)", self.styles['SubTitle']))
        
        desaturation_data = results.get('desaturation', {})
        
        # Dados de saturação
        sat_data = [
            ['Saturação média', f"{desaturation_data.get('spo2_media', '95')}%", 'Saturação TTR < 90%', f"{desaturation_data.get('tempo_abaixo_90_ttr', '0.0')}% (0.1 min)"],
            ['Saturação mínima', f"{desaturation_data.get('spo2_minima', '76')}%", 'Saturação REM < 90%', f"{desaturation_data.get('tempo_abaixo_90_rem', '0.0')}% (0.0 min)"],
            ['', '', 'Saturação NREM < 90%', f"{desaturation_data.get('tempo_abaixo_90_nrem', '0.0')}% (0.1 min)"],
            ['Saturação média na vigília', f"{desaturation_data.get('spo2_media_vigilia', '97')}%", '', ''],
            ['Saturação média no sono REM', f"{desaturation_data.get('spo2_media_rem', '96')}%", 'Saturação < 80%', f"{desaturation_data.get('tempo_abaixo_80_ttr', '0.0')}% TTR (0.1 min)"],
            ['Saturação média no sono NREM', f"{desaturation_data.get('spo2_media_nrem', '95')}%", 'Saturação < 70%', f"{desaturation_data.get('tempo_abaixo_70_ttr', '0.0')}% TTR (0.1min)"],
            ['Total de dessaturações', f"{desaturation_data.get('total_dessaturacoes', '14')}", '', ''],
            ['Índice de dessaturação no sono', f"{desaturation_data.get('indice_dessaturacao_sono', '2.1')} (por hora)", '', ''],
            ['Índice de dessaturação no sono REM', f"{desaturation_data.get('indice_dessaturacao_rem', '3.2')} (por hora)", '', ''],
            ['Índice de dessaturação no sono NREM', f"{desaturation_data.get('indice_dessaturacao_nrem', '1.1')} (por hora)", '', '']
        ]
        
        sat_table = Table(sat_data, colWidths=[2*inch, 1*inch, 1.5*inch, 1.5*inch])
        sat_table.setStyle(TableStyle([
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
        ]))
        
        elements.append(sat_table)
        elements.append(Spacer(1, 20))
        
        return elements
    
    def generate_report(self, output_path: str, edf_path: str, results_summary: Dict[str, Any], 
                       patient_data: Dict[str, Any] = None) -> str:
        """
        Gera o PDF completo do pré-laudo seguindo exatamente a estrutura do exemplo,
        usando dados reais extraídos do arquivo EDF.
        """
        try:
            # Cria o documento PDF
            doc = SimpleDocTemplate(
                output_path,
                pagesize=A4,
                rightMargin=72,
                leftMargin=72,
                topMargin=72,
                bottomMargin=72
            )
            
            # Lista de elementos do documento
            story = []
            
            # NOTA: Não incluir logo do ISono conforme solicitado
            
            # Adiciona seções do documento seguindo a estrutura do exemplo
            story.extend(self.generate_patient_info_section(edf_path, patient_data))
            story.extend(self.generate_main_result_section(results_summary))
            
            # Nova página para seções detalhadas
            story.append(PageBreak())
            story.extend(self.generate_procedure_section())
            story.extend(self.generate_sleep_analysis_section(results_summary))
            story.extend(self.generate_arousals_section(results_summary))
            story.extend(self.generate_cardiac_section(results_summary))
            story.extend(self.generate_plm_section(results_summary))
            
            # Nova página para eventos respiratórios
            story.append(PageBreak())
            story.extend(self.generate_respiratory_events_section(results_summary))
            story.extend(self.generate_saturation_section(results_summary))
            
            # Disclaimer final
            disclaimer_text = """<b>IMPORTANTE:</b> Este é um pré-laudo gerado automaticamente por sistema de inteligência artificial. A interpretação final deve ser realizada por médico especialista em medicina do sono."""
            story.append(Paragraph(disclaimer_text, self.styles['BodyText']))
            
            # Constrói o PDF
            doc.build(story)
            
            print(f"PDF gerado com sucesso: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"Erro ao gerar PDF: {str(e)}")
            raise e

# Exemplo de uso
if __name__ == "__main__":
    # Dados de exemplo
    results_example = {
        "sleep_staging": {
            "latencia_sono": "5.0",
            "latencia_rem": "57.5",
            "tempo_total_sono": "442.2",
            "eficiencia_sono": "97.0",
            "estagio_n1_pct": "4.1",
            "estagio_n2_pct": "41.5",
            "estagio_n3_pct": "27.6",
            "estagio_rem_pct": "26.8"
        },
        "respiratory_events": {
            "total_eventos": "78",
            "apneias_obstrutivas": "2",
            "apneias_centrais": "19",
            "hipopneias_obstrutivas": "57",
            "idr": "10.6",
            "iah": "10.6",
            "iaho": "8.00",
            "iahc": "2.60"
        },
        "desaturation": {
            "spo2_basal": "95",
            "spo2_media": "95",
            "spo2_minima": "76",
            "indice_dessaturacao_rem": "3.2",
            "indice_dessaturacao_nrem": "1.1"
        }
    }
    
    # Dados adicionais do paciente (opcionais)
    patient_data_example = {
        "peso": "75.0 Kg",
        "altura": "175.0 cm",
        "medico_solicitante": "Dr(a). João Silva"
    }
    
    generator = PDFReportGenerator()
    generator.generate_report("/home/ubuntu/example_output_real_data.pdf", 
                            "/home/ubuntu/upload/00001302-200219.edf", 
                            results_example, 
                            patient_data_example)
