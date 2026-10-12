import { defineConfig,devices } from "@playwright/test";
export default defineConfig({testDir:'./tests/ui',timeout:60000,use:{baseURL:'http://127.0.0.1:3100',trace:'retain-on-failure'},projects:[{name:'desktop',use:{...devices['Desktop Chrome'],viewport:{width:1440,height:1000}}},{name:'mobile',use:{...devices['Pixel 7']}}]});
