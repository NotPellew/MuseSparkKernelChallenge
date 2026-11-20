# Source from a script that has resolved box and repo.
verify_seal() {
    local seal=$1
    [[ $seal =~ ^[0-9a-f]{32}$ ]] || return 3
    printf '%s  %s\n' "$seal" "$box/SEALED.md5" | md5sum -c || return 3
    (cd "$repo" && md5sum -c --quiet "$box/SEALED.md5") || return 3
    diff -u \
        <(awk '$2 ~ /\/stage\/wheels\// {print $2}' "$box/SEALED.md5" | LC_ALL=C sort) \
        <(cd "$repo" && find "${box#"$repo"/}/stage/wheels" -maxdepth 1 -name '*.whl' -print | LC_ALL=C sort) \
        || return 3
}
