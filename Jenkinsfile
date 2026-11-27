pipeline {
    agent any

    options {
        timestamps()
        disableConcurrentBuilds()
    }

    environment {
        CI_VENV = '.venv-ci'
        PYTHONUTF8 = '1'
        PYTHONDONTWRITEBYTECODE = '1'
    }

    stages {
        stage('Prepare Python') {
            steps {
                bat '''
                    @echo off
                    if exist "%CI_VENV%" rmdir /s /q "%CI_VENV%"
                    where.exe python
                    if errorlevel 1 exit /b 1
                    python --version
                    if errorlevel 1 exit /b 1
                    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 'Python 3.11 or newer is required')"
                    if errorlevel 1 exit /b 1
                    python -m venv "%CI_VENV%"
                    if errorlevel 1 exit /b 1
                    "%CI_VENV%\\Scripts\\python.exe" -m pip install --upgrade pip
                    if errorlevel 1 exit /b 1
                    "%CI_VENV%\\Scripts\\python.exe" -m pip install -r requirements.txt flake8
                '''
            }
        }

        stage('Lint and syntax') {
            steps {
                bat '''
                    @echo off
                    "%CI_VENV%\\Scripts\\flake8.exe" src/ --count --select=E9,F63,F7,F82 --show-source --statistics
                    if errorlevel 1 exit /b 1
                    "%CI_VENV%\\Scripts\\flake8.exe" src/ --count --exit-zero --max-line-length=120 --statistics
                    if errorlevel 1 exit /b 1
                    "%CI_VENV%\\Scripts\\python.exe" -m compileall -q src
                '''
            }
        }

        stage('Prepare release assets') {
            when {
                branch 'master'
            }
            steps {
                bat '''
                    @echo off
                    "%CI_VENV%\\Scripts\\python.exe" scripts\\prepare_ci_assets.py
                '''
            }
        }

        stage('Unit tests') {
            steps {
                bat '''
                    @echo off
                    "%CI_VENV%\\Scripts\\python.exe" -m pytest tests -v --junitxml=reports\\junit.xml
                '''
            }
        }

        stage('Validate dataset') {
            steps {
                bat '''
                    @echo off
                    if not exist artifacts\\datasets\\processed\\data.yaml (
                        if /i "%BRANCH_NAME%"=="master" exit /b 1
                        echo Dataset files are absent on this non-release branch; dataset validation is not applicable.
                        exit /b 0
                    )
                    "%CI_VENV%\\Scripts\\python.exe" src\\data\\validate_yolo_dataset.py --root artifacts\\datasets\\processed
                '''
            }
        }

        stage('Model quality gate') {
            steps {
                bat '''
                    @echo off
                    if not exist artifacts\\checkpoints\\yolo11n_best.pt (
                        if /i "%BRANCH_NAME%"=="master" exit /b 1
                        echo Checkpoint is absent on this non-release branch; model quality gate is not applicable.
                        exit /b 0
                    )
                    if not exist artifacts\\datasets\\processed\\data.yaml exit /b 1
                    "%CI_VENV%\\Scripts\\python.exe" -m pip install -r requirements-quality.txt
                    if errorlevel 1 exit /b 1
                    "%CI_VENV%\\Scripts\\python.exe" src\\models\\evaluate.py --checkpoint artifacts\\checkpoints\\yolo11n_best.pt --split test --no-mlflow
                    if errorlevel 1 exit /b 1
                    "%CI_VENV%\\Scripts\\python.exe" src\\models\\risk_quality_checks.py --checkpoint yolo11n
                '''
            }
        }

        stage('Build Docker images') {
            steps {
                bat '''
                    @echo off
                    where.exe docker
                    if errorlevel 1 exit /b 1
                    docker version
                    if errorlevel 1 exit /b 1
                    docker build --tag "ecopulse-api:%BUILD_NUMBER%" --file Dockerfile .
                    if errorlevel 1 exit /b 1
                    docker build --tag "ecopulse-mlflow:%BUILD_NUMBER%" --file Dockerfile.mlflow .
                '''
            }
        }

        stage('Deploy MLflow to Render') {
            when {
                branch 'master'
            }
            steps {
                withCredentials([
                    string(credentialsId: 'render-mlflow-deploy-hook', variable: 'RENDER_MLFLOW_DEPLOY_HOOK_URL')
                ]) {
                    bat '''
                        @echo off
                        curl.exe --fail --silent --show-error --request POST "%RENDER_MLFLOW_DEPLOY_HOOK_URL%"
                        if errorlevel 1 exit /b 1
                        echo Render accepted the MLflow deploy-hook request. Check Render deploy events and health to confirm deployment success.
                    '''
                }
                withCredentials([
                    string(credentialsId: 'render-mlflow-health-url', variable: 'RENDER_MLFLOW_HEALTH_URL')
                ]) {
                    powershell '''
                        ./scripts/wait_for_health.ps1 -Url $env:RENDER_MLFLOW_HEALTH_URL -TimeoutSeconds 600
                    '''
                }
            }
        }

        stage('Register gated model candidate') {
            when {
                branch 'master'
            }
            steps {
                withCredentials([
                    string(credentialsId: 'mlflow-tracking-uri', variable: 'MLFLOW_RELEASE_TRACKING_URI'),
                    usernamePassword(credentialsId: 'mlflow-tracking-auth', usernameVariable: 'MLFLOW_TRACKING_USERNAME', passwordVariable: 'MLFLOW_TRACKING_PASSWORD')
                ]) {
                    bat '''
                        @echo off
                        "%CI_VENV%\\Scripts\\python.exe" src\\models\\registry.py --tracking-uri "%MLFLOW_RELEASE_TRACKING_URI%" --name yolo11n --checkpoint artifacts\\checkpoints\\yolo11n_best.pt --evaluation reports\\yolo11n_best_test_evaluation.json --risk reports\\model_risk_quality_report.json
                    '''
                }
            }
        }

        stage('Deploy API to Render') {
            when {
                branch 'master'
            }
            steps {
                withCredentials([
                    string(credentialsId: 'render-api-deploy-hook', variable: 'RENDER_API_DEPLOY_HOOK_URL')
                ]) {
                    bat '''
                        @echo off
                        curl.exe --fail --silent --show-error --request POST "%RENDER_API_DEPLOY_HOOK_URL%"
                        if errorlevel 1 exit /b 1
                        echo Render accepted the API deploy-hook request. Check Render deploy events and health to confirm deployment success.
                    '''
                }
                withCredentials([
                    string(credentialsId: 'render-api-health-url', variable: 'RENDER_API_HEALTH_URL')
                ]) {
                    powershell '''
                        ./scripts/wait_for_health.ps1 -Url $env:RENDER_API_HEALTH_URL -TimeoutSeconds 600
                    '''
                }
            }
        }
    }

    post {
        always {
            junit testResults: 'reports/junit.xml', allowEmptyResults: true
            archiveArtifacts artifacts: 'reports/*evaluation*.json,reports/model_risk_quality_report.*,reports/deepchecks_*_quality.*,reports/production_drift.*,reports/junit.xml', allowEmptyArchive: true
            bat '@echo off\r\nif exist "%CI_VENV%" rmdir /s /q "%CI_VENV%"'
        }
    }
}
