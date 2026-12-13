{{- define "bsl.labels" -}}
app.kubernetes.io/name: bsl
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
{{- end }}

{{- define "bsl.selector" -}}
app.kubernetes.io/name: bsl
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{- define "bsl.tag" -}}
{{ .Values.image.tag | default (printf "v%s" .Chart.AppVersion) }}
{{- end }}

{{- define "bsl.cycleImage" -}}
{{ .Values.image.repository }}:{{ include "bsl.tag" . }}
{{- end }}

{{- define "bsl.serveImage" -}}
{{ .Values.image.repository }}:serve-{{ include "bsl.tag" . }}
{{- end }}

{{/* the image runs as user 1000; no root, no privilege escalation, read-only root filesystem */}}
{{- define "bsl.podSecurity" -}}
runAsNonRoot: true
runAsUser: 1000
runAsGroup: 1000
fsGroup: 1000
seccompProfile:
  type: RuntimeDefault
{{- end }}

{{- define "bsl.containerSecurity" -}}
allowPrivilegeEscalation: false
readOnlyRootFilesystem: true
capabilities:
  drop: ["ALL"]
{{- end }}

{{- define "bsl.dbSecret" -}}
{{ .Values.database.secretName | default (printf "%s-db" .Release.Name) }}
{{- end }}

{{/* the database URL, optional: without the Secret, the API predicts and bookings answer 503 */}}
{{- define "bsl.dbEnv" -}}
- name: BSL_DATABASE_URL
  valueFrom:
    secretKeyRef:
      name: {{ include "bsl.dbSecret" . }}
      key: url
      optional: true
{{- end }}

{{/* optional GitHub token from the Secret <release>-github: avoids the anonymous API rate limit (CI sets it) */}}
{{- define "bsl.githubToken" -}}
- name: GITHUB_TOKEN
  valueFrom:
    secretKeyRef:
      name: {{ .Release.Name }}-github
      key: token
      optional: true
{{- end }}

{{/* the root filesystem is read-only: uv and Python write only under /tmp */}}
{{- define "bsl.uvEnv" -}}
- name: HOME
  value: /tmp
- name: UV_CACHE_DIR
  value: /tmp/uv-cache
- name: BSL_REPO
  value: {{ .Values.state.repo | quote }}
- name: BSL_STATE_BRANCH
  value: {{ .Values.state.branch | quote }}
{{- end }}
