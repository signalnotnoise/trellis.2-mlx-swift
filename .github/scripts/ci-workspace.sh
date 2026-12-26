#!/bin/bash
# Per-run scratch directory for TRELLIS.2's self-hosted CI job.
#
# prepare creates ${GITHUB_WORKSPACE}/.trellis2-ci/${TRELLIS2_RUN_SCOPE}
# and publishes its subpaths through GITHUB_ENV. cleanup deletes that directory
# and checkout-local .build, .swiftpm, Package.resolved, and
# Integrations/MLX3D/Package.resolved files this job may have written.
# cleanup always exits 0.
#
# Scope is one path segment (run id, run attempt, platform). Paths are resolved
# and must stay inside the workspace. The script runs as the runner user.

prepare() {
  workspace_real=$(cd "${GITHUB_WORKSPACE}" && pwd -P) || {
    printf '%s\n' "ci-workspace: cannot resolve GITHUB_WORKSPACE" >&2
    exit 1
  }
  scope=$(require_scope) || exit 1
  if [[ -z "${GITHUB_ENV:-}" ]]; then
    printf '%s\n' "ci-workspace: GITHUB_ENV is required for prepare" >&2
    exit 1
  fi

  parent="${workspace_real}/.trellis2-ci"
  if [[ -L "${parent}" ]]; then
    printf '%s\n' "ci-workspace: refusing symlink at ${parent}" >&2
    exit 1
  fi

  scratch="${parent}/${scope}"
  if [[ -L "${scratch}" ]]; then
    printf '%s\n' "ci-workspace: refusing symlink at ${scratch}" >&2
    exit 1
  fi

  mkdir -p \
    "${scratch}/derived" \
    "${scratch}/provider-derived" \
    "${scratch}/source-packages" \
    "${scratch}/provider-source-packages" \
    "${scratch}/package-cache" \
    "${scratch}/tmp" \
    "${scratch}/module-cache" || {
    printf '%s\n' "ci-workspace: cannot create ${scratch}" >&2
    exit 1
  }

  scratch_real=$(cd "${scratch}" && pwd -P) || {
    printf '%s\n' "ci-workspace: cannot resolve ${scratch}" >&2
    exit 1
  }
  if [[ "${scratch_real}" != "${workspace_real}/.trellis2-ci/${scope}" ]]; then
    printf '%s\n' "ci-workspace: scratch resolved outside the workspace (${scratch_real})" >&2
    exit 1
  fi

  printf 'scope=%s\n' "${scope}" > "${scratch}/.trellis2-ci-owned"

  append_env TRELLIS2_SCRATCH "${scratch_real}"
  append_env TRELLIS2_DERIVED "${scratch_real}/derived"
  append_env TRELLIS2_PROVIDER_DERIVED "${scratch_real}/provider-derived"
  append_env TRELLIS2_SOURCE_PACKAGES "${scratch_real}/source-packages"
  append_env TRELLIS2_PROVIDER_SOURCE_PACKAGES "${scratch_real}/provider-source-packages"
  append_env TRELLIS2_PACKAGE_CACHE "${scratch_real}/package-cache"
  append_env TRELLIS2_TMP "${scratch_real}/tmp"
  append_env TRELLIS2_MODULE_CACHE "${scratch_real}/module-cache"
  printf '%s\n' "ci-workspace: prepared ${scratch_real}"
}

# cleanup always exits 0, including when the scratch directory is absent or a
# removal command fails.
cleanup() {
  cleanup_body || printf '%s\n' "ci-workspace: cleanup error ignored"
  exit 0
}

cleanup_body() {
  if [[ -z "${GITHUB_WORKSPACE:-}" || ! -d "${GITHUB_WORKSPACE}" ]]; then
    printf '%s\n' "ci-workspace: no workspace; nothing to clean"
    return 0
  fi
  workspace_real=$(cd "${GITHUB_WORKSPACE}" && pwd -P) || {
    printf '%s\n' "ci-workspace: cannot resolve workspace; nothing to clean"
    return 0
  }
  scope=$(require_scope) || {
    printf '%s\n' "ci-workspace: refusing cleanup for an unsafe scope"
    return 0
  }

  scratch="${workspace_real}/.trellis2-ci/${scope}"
  if [[ -L "${scratch}" || -L "${workspace_real}/.trellis2-ci" ]]; then
    printf '%s\n' "ci-workspace: refusing to follow a symlink at ${scratch}"
    return 0
  fi
  if [[ ! -d "${scratch}" ]]; then
    printf '%s\n' "ci-workspace: no scratch directory at ${scratch}"
    return 0
  fi

  scratch_real=$(cd "${scratch}" && pwd -P) || {
    printf '%s\n' "ci-workspace: cannot resolve scratch; not deleting"
    return 0
  }
  if [[ "${scratch_real}" != "${workspace_real}/.trellis2-ci/${scope}" ]]; then
    printf '%s\n' "ci-workspace: scratch resolved outside the workspace; not deleting"
    return 0
  fi

  marker="${scratch_real}/.trellis2-ci-owned"
  if [[ ! -f "${marker}" ]]; then
    printf '%s\n' "ci-workspace: missing ownership marker; not deleting"
    return 0
  fi
  owned=$(head -n 1 "${marker}") || owned=""
  if [[ "${owned}" != "scope=${scope}" ]]; then
    printf '%s\n' "ci-workspace: ownership marker does not match this run; not deleting"
    return 0
  fi

  remove_tree "${scratch_real}"
  remove_workspace_child "${workspace_real}" ".build"
  remove_workspace_child "${workspace_real}" ".swiftpm"
  remove_workspace_child "${workspace_real}" "Package.resolved"
  remove_workspace_child "${workspace_real}" "Integrations/MLX3D/Package.resolved"
  return 0
}

require_scope() {
  scope="${TRELLIS2_RUN_SCOPE:-}"
  if [[ -z "${scope}" || "${scope}" == "." || "${scope}" == ".." ]]; then
    printf '%s\n' "ci-workspace: TRELLIS2_RUN_SCOPE must be a single path segment" >&2
    return 1
  fi
  case "${scope}" in
    *[!A-Za-z0-9._-]*)
      printf '%s\n' "ci-workspace: TRELLIS2_RUN_SCOPE contains unexpected characters" >&2
      return 1
      ;;
  esac
  printf '%s\n' "${scope}"
}

append_env() {
  printf '%s=%s\n' "$1" "$2" >> "${GITHUB_ENV}"
}

remove_tree() {
  target="$1"
  if [[ -z "${target}" || "${target}" == "/" || "${target}" == "${workspace_real}" ]]; then
    printf '%s\n' "ci-workspace: refusing to remove ${target}"
    return 0
  fi
  # Quoted prefix so characters in the workspace path stay literal.
  if [[ "${target}" != "${workspace_real}/.trellis2-ci/"* ]]; then
    printf '%s\n' "ci-workspace: refusing to remove ${target}"
    return 0
  fi
  if [[ "${TRELLIS2_CI_DRY_RUN:-}" == "1" ]]; then
    printf '%s\n' "ci-workspace: dry-run rm -rf ${target}"
    return 0
  fi
  rm -rf "${target}" || printf '%s\n' "ci-workspace: failed to remove ${target} (ignored)"
}

remove_workspace_child() {
  root="$1"
  name="$2"
  case "${name}" in
    .build|.swiftpm|Package.resolved|Integrations/MLX3D/Package.resolved) ;;
    *)
      printf '%s\n' "ci-workspace: refusing to remove child ${name}"
      return 0
      ;;
  esac
  target="${root}/${name}"
  if [[ ! -e "${target}" && ! -L "${target}" ]]; then
    return 0
  fi
  if [[ -L "${target}" ]]; then
    # Drop the symlink itself. Do not walk a link that points outside the
    # workspace.
    if [[ "${TRELLIS2_CI_DRY_RUN:-}" == "1" ]]; then
      printf '%s\n' "ci-workspace: dry-run rm symlink ${target}"
      return 0
    fi
    rm -f "${target}" || printf '%s\n' "ci-workspace: failed to remove symlink ${target} (ignored)"
    return 0
  fi
  if [[ "${name}" == "Integrations/MLX3D/Package.resolved" ]]; then
    if [[ -L "${root}/Integrations" || -L "${root}/Integrations/MLX3D" ]]; then
      printf '%s\n' "ci-workspace: refusing to traverse symlink for ${name}"
      return 0
    fi
  fi
  if [[ "${TRELLIS2_CI_DRY_RUN:-}" == "1" ]]; then
    printf '%s\n' "ci-workspace: dry-run rm -rf ${target}"
    return 0
  fi
  rm -rf "${target}" || printf '%s\n' "ci-workspace: failed to remove ${target} (ignored)"
}

command_name="${1:-}"
case "${command_name}" in
  prepare) prepare ;;
  cleanup) cleanup ;;
  *)
    printf '%s\n' "usage: ci-workspace.sh prepare|cleanup" >&2
    exit 2
    ;;
esac
