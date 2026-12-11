// Who is signed in, shared by every page. The token lives in localStorage (services/api.js).
import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { getMe, getToken, login as apiLogin, logout as apiLogout, register as apiRegister, setToken, SIGNED_OUT } from "./services/api";

const AuthContext = createContext(null);
const RANK = { user: 0, analyst: 1, admin: 2 };

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(Boolean(getToken()));

  const refresh = useCallback(() => {
    if (!getToken()) { setUser(null); setLoading(false); return Promise.resolve(null); }
    return getMe().then((u) => { setUser(u); return u; })
      .catch(() => { setUser(null); return null; })
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    refresh();
    const out = () => setUser(null);                    // any 401 (expired or revoked session) signs out
    window.addEventListener(SIGNED_OUT, out);
    return () => window.removeEventListener(SIGNED_OUT, out);
  }, [refresh]);

  const signIn = async (email, password) => {
    const r = await apiLogin(email, password);
    setToken(r.token); setUser(r.user); return r.user;
  };
  const signUp = async (data) => {
    const r = await apiRegister(data);
    setToken(r.token); setUser(r.user); return r.user;
  };
  const signOut = async () => { await apiLogout(); setUser(null); };
  const can = (role) => Boolean(user) && RANK[user.role] >= RANK[role];

  return (
    <AuthContext.Provider value={{ user, setUser, loading, signIn, signUp, signOut, refresh, can }}>
      {children}
    </AuthContext.Provider>
  );
}

export const useAuth = () => useContext(AuthContext);
