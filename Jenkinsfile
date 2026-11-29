pipeline {
    // Keep the 10 GB DVC dataset checkout off the system drive.
    agent {
        node {
            label 'built-in'
            customWorkspace "D:/jenkins-workspace/${env.JOB_NAME}"
        }
    }

    options {
        timestamps()
        disableConcurrentBuilds()
        timeout(time: 4, unit: 'HOURS')
    }

    environment {
        // Override ECOPULSE_JENKINS_CACHE on the Jenkins agent to choose its cache drive.
        CI_CACHE_ROOT = "${env.ECOPULSE_JENKINS_CACHE ?: 'D:/mlops/.cache/jenkins'}"
        CI_CACHE_DIR = "${env.ECOPULSE_JENKINS_CACHE ?: 'D:/mlops/.cache/jenkins'}/ecopulse"
        CI_VENV = "${env.ECOPULSE_JENKINS_CACHE ?: 'D:/mlops/.cache/jenkins'}/ecopulse/venv-py314"
        PIP_CACHE_DIR = "${env.ECOPULSE_JENKINS_CACHE ?: 'D:/mlops/.cache/jenkins'}/pip"
        DVC_CACHE_DIR = "${env.ECOPULSE_JENKINS_CACHE ?: 'D:/mlops/.cache/jenkins'}/dvc"
        // Override ECOPULSE_DVC_REMOTE on the Jenkins agent for a shared/cloud remote.
        DVC_REMOTE_URL = "${env.ECOPULSE_DVC_REMOTE ?: 'D:/mlops-dvc-storage'}"
        RENDER_API_HEALTH_URL = 'https://plastic-reduction-campaign-2.onrender.com/health'
        PYTHONUTF8 = '1'
        PYTHONDONTWRITEBYTECODE = '1'
    }

    stages {
        stage('Agent preflight') {
            steps {
                powershell '''
                    $ErrorActionPreference = 'Stop'
                    $env:CI_CACHE_DIR = Join-Path $env:CI_CACHE_ROOT 'ecopulse'
                    $env:PIP_CACHE_DIR = Join-Path $env:CI_CACHE_ROOT 'pip'
                    $env:DVC_CACHE_DIR = Join-Path $env:CI_CACHE_ROOT 'dvc'
                    if (-not (Get-Command py -ErrorAction SilentlyContinue)) { throw 'Install the Windows Python Launcher and Python 3.14 on the Jenkins agent.' }
                    py -3.14 --version
                    if ($LASTEXITCODE -ne 0) { throw 'Python 3.14 is required; the project dependencies are tested with Python 3.14.' }
                    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { throw 'Docker CLI is missing on the Jenkins agent.' }
                    docker version
                    if ($LASTEXITCODE -ne 0) { throw 'Docker Desktop must be running and reachable by the Jenkins service account.' }
                    $dockerOs = docker info --format '{{.OSType}}'
                    if ($LASTEXITCODE -ne 0 -or $dockerOs -ne 'linux') { throw 'Docker Desktop must be switched to Linux containers.' }
                    $cacheRoot = [System.IO.Path]::GetPathRoot($env:CI_CACHE_ROOT)
                    $cacheDrive = Get-PSDrive -Name $cacheRoot.Substring(0, 1) -ErrorAction SilentlyContinue
                    if (-not $cacheDrive) { throw "CI cache drive is unavailable: $cacheRoot. Set ECOPULSE_JENKINS_CACHE to a writable path." }
                    $freeGb = [math]::Round($cacheDrive.Free / 1GB, 1)
                    if ($freeGb -lt 20) { throw "The CI cache drive ($cacheRoot) needs at least 20 GB free; found $freeGb GB." }
                    $workspaceRoot = [System.IO.Path]::GetPathRoot($env:WORKSPACE)
                    $workspaceDriveName = $workspaceRoot.Substring(0, 1)
                    $workspaceDrive = Get-PSDrive -Name $workspaceDriveName
                    $workspaceFreeGb = [math]::Round($workspaceDrive.Free / 1GB, 1)
                    if ($workspaceFreeGb -lt 20) { throw "The Jenkins workspace drive ($workspaceRoot) needs at least 20 GB free for the DVC dataset. Configure the Multibranch workspace on D: if this drive is low; found $workspaceFreeGb GB." }
                    if ($env:DVC_REMOTE_URL -match '^[A-Za-z]:' -and -not (Test-Path -LiteralPath $env:DVC_REMOTE_URL -PathType Container)) {
                        throw "Configured local DVC remote is unavailable: $env:DVC_REMOTE_URL. Set ECOPULSE_DVC_REMOTE to a reachable DVC remote."
                    }
                    New-Item -ItemType Directory -Force -Path $env:CI_CACHE_DIR,$env:PIP_CACHE_DIR,$env:DVC_CACHE_DIR | Out-Null
                    $cacheProbe = Join-Path $env:CI_CACHE_DIR 'write-test.tmp'
                    Set-Content -Path $cacheProbe -Value 'ok'
                    Remove-Item -LiteralPath $cacheProbe -Force
                    Write-Output "Agent preflight passed. D: free: $freeGb GB; workspace free: $workspaceFreeGb GB ($workspaceRoot)."
                '''
            }
        }

        stage('Release credentials preflight') {
            when {
                branch 'master'
            }
            steps {
                withCredentials([
                    string(credentialsId: 'render-api-deploy-hook', variable: 'RENDER_API_DEPLOY_HOOK_URL')
                ]) {
                    powershell '''
                        $ErrorActionPreference = 'Stop'
                        $hook = [uri]$env:RENDER_API_DEPLOY_HOOK_URL
                        $health = [uri]$env:RENDER_API_HEALTH_URL
                        if ($hook.Scheme -ne 'https') { throw 'The Render deploy-hook credential must be an HTTPS URL.' }
                        if ($health.Scheme -ne 'https' -or $health.AbsolutePath.TrimEnd('/') -ne '/health') { throw 'RENDER_API_HEALTH_URL in Jenkinsfile must be the full HTTPS service /health URL.' }
                        Write-Output 'Render release credentials are present and have valid URL formats.'
                    '''
                }
            }
        }

        stage('Prepare Python') {
            steps {
                bat '''
                    @echo off
                    set "CI_CACHE_DIR=%CI_CACHE_ROOT%\\ecopulse"
                    set "CI_VENV=%CI_CACHE_DIR%\\venv-py314"
                    set "PIP_CACHE_DIR=%CI_CACHE_ROOT%\\pip"
                    set "DVC_CACHE_DIR=%CI_CACHE_ROOT%\\dvc"
                    if not exist "%CI_CACHE_DIR%" mkdir "%CI_CACHE_DIR%"
                    if not exist "%PIP_CACHE_DIR%" mkdir "%PIP_CACHE_DIR%"
                    where.exe py
                    if errorlevel 1 exit /b 1
                    py -3.14 --version
                    if errorlevel 1 exit /b 1
                    if exist "%CI_VENV%\\Scripts\\python.exe" (
                        "%CI_VENV%\\Scripts\\python.exe" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 14) else 1)"
                        if errorlevel 1 rmdir /s /q "%CI_VENV%"
                    )
                    if not exist "%CI_VENV%\\Scripts\\python.exe" py -3.14 -m venv "%CI_VENV%"
                    if errorlevel 1 exit /b 1
                    "%CI_VENV%\\Scripts\\python.exe" -c "import sys; assert sys.version_info[:2] == (3, 14), sys.version"
                    if errorlevel 1 exit /b 1
                    "%CI_VENV%\\Scripts\\python.exe" -m pip install --disable-pip-version-check -r requirements-quality.txt flake8
                    if errorlevel 1 exit /b 1
                    "%CI_VENV%\\Scripts\\python.exe" -m pip check
                    if errorlevel 1 exit /b 1
                    "%CI_VENV%\\Scripts\\python.exe" -m dvc config --local cache.dir "%DVC_CACHE_DIR%"
                    if errorlevel 1 exit /b 1
                    "%CI_VENV%\\Scripts\\python.exe" -m dvc remote modify --local localstorage url "%DVC_REMOTE_URL%"
                    if errorlevel 1 exit /b 1
                '''
            }
        }

        stage('Lint and syntax') {
            steps {
                bat '''
                    @echo off
                    set "CI_CACHE_DIR=%CI_CACHE_ROOT%\\ecopulse"
                    set "CI_VENV=%CI_CACHE_DIR%\\venv-py314"
                    set "PIP_CACHE_DIR=%CI_CACHE_ROOT%\\pip"
                    set "DVC_CACHE_DIR=%CI_CACHE_ROOT%\\dvc"
                    "%CI_VENV%\\Scripts\\flake8.exe" src/ --count --select=E9,F63,F7,F82 --show-source --statistics
                    if errorlevel 1 exit /b 1
                    "%CI_VENV%\\Scripts\\flake8.exe" src/ --count --exit-zero --max-line-length=120 --statistics
                    if errorlevel 1 exit /b 1
                    "%CI_VENV%\\Scripts\\python.exe" -m compileall -q src
                '''
            }
        }

        stage('Validate monitoring config') {
            steps {
                bat '''
                    @echo off
                    "%CI_VENV%\\Scripts\\python.exe" scripts\\validate_monitoring_config.py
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
                    "%CI_VENV%\\Scripts\\python.exe" -m pytest tests -v -p no:cacheprovider --junitxml=reports\\junit.xml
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
                '''
            }
        }

        stage('Smoke test Docker image') {
            steps {
                powershell '''
                    $ErrorActionPreference = 'Stop'
                    $containerName = "ecopulse-ci-$env:BUILD_NUMBER"
                    $imageTag = "ecopulse-api:$env:BUILD_NUMBER"
                    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
                    $listener.Start()
                    $hostPort = $listener.LocalEndpoint.Port
                    $listener.Stop()
                    $started = $false
                    try {
                        docker run --detach --name $containerName --publish "127.0.0.1:${hostPort}:8000" --env 'ECOPULSE_DISABLE_MLFLOW=true' $imageTag
                        if ($LASTEXITCODE -ne 0) { throw 'Docker container failed to start.' }
                        $started = $true
                        $healthUrl = "http://127.0.0.1:$hostPort/health"
                        $deadline = (Get-Date).AddSeconds(240)
                        $healthy = $false
                        while ((Get-Date) -lt $deadline) {
                            $containerState = docker inspect --format '{{.State.Status}}' $containerName 2>$null
                            if ($LASTEXITCODE -ne 0 -or $containerState.Trim() -ne 'running') {
                                $containerLogs = docker logs $containerName 2>&1 | Out-String
                                throw "Docker smoke-test container stopped before becoming healthy. Container logs:`n$containerLogs"
                            }
                            try {
                                $response = Invoke-WebRequest -Uri $healthUrl -Method Get -TimeoutSec 10 -UseBasicParsing
                                $health = $response.Content | ConvertFrom-Json
                                if ($response.StatusCode -eq 200 -and $health.status -eq 'healthy' -and $health.model_loaded -eq $true) {
                                    $healthy = $true
                                    break
                                }
                            } catch {
                                Write-Output "Waiting for container health: $($_.Exception.Message)"
                            }
                            Start-Sleep -Seconds 5
                        }
                        if (-not $healthy) {
                            $containerLogs = docker logs $containerName 2>&1 | Out-String
                            throw "Container did not report healthy with its model loaded within 240 seconds. Container logs:`n$containerLogs"
                        }
                        Write-Output 'Docker smoke test passed: API health and model-loaded checks are healthy.'
                    } finally {
                        if ($started) { docker rm --force $containerName | Out-Null }
                    }
                '''
            }
        }

        stage('Approve Render deployment') {
            when {
                branch 'master'
            }
            steps {
                input message: 'All CI gates passed. Approve deployment of this build to the existing Render production service?', ok: 'Approve Render deployment'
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
                powershell '''
                    ./scripts/wait_for_health.ps1 -Url $env:RENDER_API_HEALTH_URL -TimeoutSeconds 1200
                '''
            }
        }
    }

    post {
        always {
            junit testResults: 'reports/junit.xml', allowEmptyResults: true
            archiveArtifacts artifacts: 'reports/*evaluation*.json,reports/model_risk_quality_report.*,reports/deepchecks_*_quality.*,reports/production_drift.*,reports/junit.xml', allowEmptyArchive: true
            powershell '''
                if (Get-Command docker -ErrorAction SilentlyContinue) {
                    $tag = "ecopulse-api:$env:BUILD_NUMBER"
                    docker image inspect $tag *> $null
                    if ($LASTEXITCODE -eq 0) {
                        docker image rm $tag *> $null
                    }
                }
                exit 0
            '''
        }
    }
}
