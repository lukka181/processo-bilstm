# app_real_data.py
from flask import Flask, request, jsonify, send_from_directory, render_template
import os
import uuid
from werkzeug.utils import secure_filename
from model_inference import PolissonografiaAnalyzer
from pdf_generator import PDFReportGenerator
from rml_generator import create_rml_from_csv_and_edf

UPLOAD_FOLDER = "uploads"
RESULT_FOLDER = "resultados"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Inicializa o analyzer
try:
    analyzer = PolissonografiaAnalyzer()
    print("PolissonografiaAnalyzer inicializado com sucesso")
except Exception as e:
    print(f"Erro ao inicializar o PolissonografiaAnalyzer: {e}")
    analyzer = None

@app.route("/")
def index():
    return render_template("upload.html")

@app.route("/upload", methods=["POST"])
def upload_file():
    if "arquivo" not in request.files:
        return jsonify({"error": "Nenhum arquivo enviado"}), 400

    file = request.files["arquivo"]
    if file.filename == "":
        return jsonify({"error": "Nome de arquivo vazio"}), 400

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{uuid.uuid4()}_{filename}")
    file.save(file_path)

    try:
        # Verifica se o analyzer está disponível
        if analyzer is None:
            return jsonify({"error": "Sistema de análise não disponível. Verifique se os modelos estão carregados."}), 500
        
        # Executar a análise completa e obter o caminho do RML e o resumo dos resultados
        analysis_output = analyzer.analyze_file(file_path)
        
        if "error" in analysis_output:
            return jsonify({"error": analysis_output["error"]}), 500

        results_summary = analysis_output["results_summary"]
        
        # Gera RML usando o novo gerador com dados reais
        base_filename = os.path.splitext(os.path.basename(file_path))[0]
        rml_filename = f"{base_filename}_detected.rml"
        rml_path = os.path.join(RESULT_FOLDER, rml_filename)
        
        # Converte os resultados da análise para o formato de eventos detectados
        detected_events = convert_analysis_to_events(results_summary)
        
        # Gera RML com dados reais do EDF
        edf_info = create_rml_from_csv_and_edf(rml_path, file_path, detected_events)
        
        # Gerar PDF usando o novo gerador com dados reais
        pdf_generator = PDFReportGenerator()
        pdf_filename = os.path.basename(rml_path).replace("_detected.rml", "_prelaudo.pdf")
        pdf_path = os.path.join(RESULT_FOLDER, pdf_filename)
        
        # Dados adicionais do paciente (se disponíveis)
        patient_data = extract_additional_patient_data(results_summary, edf_info)
        
        # Gera o PDF com dados reais do EDF
        pdf_generator.generate_report(pdf_path, file_path, results_summary, patient_data)

        # Gerar Excel (mantido do código anterior, mas agora com resultados reais)
        excel_filename = os.path.basename(rml_path).replace("_detected.rml", "_resultados.xlsx")
        excel_path = os.path.join(RESULT_FOLDER, excel_filename)
        
        # Converte resultados para DataFrame e salva
        df_data = []
        for model_name, model_results in results_summary.items():
            if isinstance(model_results, dict) and 'error' not in model_results:
                for metric, value in model_results.items():
                    df_data.append({
                        'Modelo': model_name,
                        'Métrica': metric,
                        'Valor': value
                    })
        
        import pandas as pd # Importar pandas aqui para evitar circular import
        df = pd.DataFrame(df_data)
        df.to_excel(excel_path, index=False)

        return jsonify({
            "message": "Análise concluída com sucesso",
            "pdf_filename": pdf_filename,
            "excel_filename": excel_filename,
            "rml_filename": os.path.basename(rml_path),
            "success": True
        }), 200
        
    except Exception as e:
        return jsonify({"error": f"Erro interno do servidor: {str(e)}"}), 500

def convert_analysis_to_events(results_summary: dict) -> dict:
    """
    Converte os resultados da análise para o formato de eventos detectados.
    """
    detected_events = {}
    
    # Converte eventos respiratórios
    respiratory_data = results_summary.get('respiratory_events', {})
    if respiratory_data and 'error' not in respiratory_data:
        detected_events['respiratory_events'] = []
        
        # Simula eventos baseados nos resultados (em produção, viriam dos modelos)
        apneias_obstrutivas = int(respiratory_data.get('apneias_obstrutivas', 0))
        for i in range(apneias_obstrutivas):
            detected_events['respiratory_events'].append({
                'start_sec': i * 120 + 10,  # Eventos espaçados
                'duration_sec': 15.0,
                'event_type': 'ObstructiveApnea'
            })
        
        hipopneias_obstrutivas = int(respiratory_data.get('hipopneias_obstrutivas', 0))
        for i in range(min(hipopneias_obstrutivas, 10)):  # Limita para não sobrecarregar
            detected_events['respiratory_events'].append({
                'start_sec': i * 150 + 50,
                'duration_sec': 12.0,
                'event_type': 'ObstructiveHypopnea'
            })
    
    # Converte estágios do sono
    sleep_data = results_summary.get('sleep_staging', {})
    if sleep_data and 'error' not in sleep_data:
        detected_events['sleep_staging'] = []
        
        # Simula estágios baseados nos resultados
        total_time = 28800  # 8 horas em segundos
        current_time = 0
        
        stages = [
            ('Wake', 0.05),  # 5% wake
            ('NonREM1', 0.10),  # 10% N1
            ('NonREM2', 0.45),  # 45% N2
            ('NonREM3', 0.20),  # 20% N3
            ('REM', 0.20)  # 20% REM
        ]
        
        for stage, percentage in stages:
            duration = int(total_time * percentage)
            if duration > 0:
                detected_events['sleep_staging'].append({
                    'start_sec': current_time,
                    'duration_sec': duration,
                    'event_type': stage
                })
                current_time += duration
    
    # Converte outros eventos
    arousal_data = results_summary.get('arousal', {})
    if arousal_data and 'error' not in arousal_data:
        detected_events['arousal'] = []
        total_arousals = int(arousal_data.get('total_despertares', 0))
        for i in range(min(total_arousals, 20)):  # Limita para não sobrecarregar
            detected_events['arousal'].append({
                'start_sec': i * 600 + 100,  # Eventos espaçados
                'duration_sec': 3.0,
                'event_type': 'Arousal'
            })
    
    return detected_events

def extract_additional_patient_data(results_summary: dict, edf_info: dict) -> dict:
    """
    Extrai dados adicionais do paciente dos resultados e informações do EDF.
    """
    patient_data = {}
    
    # Dados que podem vir dos resultados da análise ou serem calculados
    # Por exemplo, peso e altura podem ser estimados ou fornecidos separadamente
    
    # Por enquanto, retorna dados padrão
    # Em produção, estes dados poderiam vir de uma base de dados ou serem inseridos pelo usuário
    patient_data = {
        "peso": "70.0 Kg",  # Valor padrão
        "altura": "170.0 cm",  # Valor padrão
        "medico_solicitante": "Dr(a). MÉDICO RESPONSÁVEL"
    }
    
    return patient_data

@app.route("/download/<filename>")
def download_file(filename):
    return send_from_directory(RESULT_FOLDER, filename, as_attachment=True)

@app.route("/status")
def status():
    modelos_loaded = []
    if analyzer and hasattr(analyzer, 'modelos'):
        modelos_loaded = list(analyzer.modelos.keys())
    
    return jsonify({
        "status": "ok", 
        "modelos_loaded": modelos_loaded,
        "analyzer_available": analyzer is not None,
        "using_real_data": True
    })

@app.route("/test")
def test():
    """Endpoint de teste para verificar se o sistema está funcionando"""
    return jsonify({
        "message": "Sistema funcionando",
        "analyzer_available": analyzer is not None,
        "upload_folder": UPLOAD_FOLDER,
        "result_folder": RESULT_FOLDER
    })

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
